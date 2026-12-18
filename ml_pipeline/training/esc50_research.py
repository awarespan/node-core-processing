"""Bounded, research-only ESC-50 audio dataset and frozen score classifier."""
import argparse, csv, hashlib, json, re, subprocess, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import acquire_airtlab as a
from .yamnet_research_benchmark import REPO, REVISION, MODEL_SHA, LABEL_SHA, EXPECTED

CLASSES = {**EXPECTED, "glass_breaking": {"Glass","Breaking","Shatter"},
           "footsteps": {"Walk, footsteps"}, "laughing": {"Laughter","Baby laughter","Belly laugh"}}
LABELS = sorted(CLASSES)

def split(fold):
    return "train" if fold in (1,2,3) else "val" if fold == 4 else "test"

def inventory(rows, blobs):
    selected = []
    groups = {}
    for r in rows:
        if r["category"] not in CLASSES:
            continue
        name = r["filename"]
        if not re.fullmatch(r"[1-5]-[0-9]+-[A-Z]-[0-9]+\.wav",name):
            raise ValueError("Unexpected filename")
        fold=int(r["fold"])
        if fold not in range(1,6) or int(name[0])!=fold:
            raise ValueError("Invalid fold")
        source=r["src_file"]
        if source in groups and groups[source]!=fold:
            raise ValueError("Source leakage")
        groups[source]=fold
        blob=blobs["audio/"+name]
        if blob["size"] != 441044:
            raise ValueError("Unexpected WAV size")
        selected.append({"name":name, "category":r["category"], "fold":fold,
                         "split":split(fold), "source":source, "sha":blob["sha"],
                         "size":blob["size"],"esc10":r["esc10"]})
    counts=Counter((r["category"],r["fold"]) for r in selected)
    if len({r["name"] for r in selected})!=len(selected) or any(counts[c,f]!=8 for c in LABELS for f in range(1,6)):
        raise ValueError("Expected eight clips per class per official fold")
    return sorted(selected,key=lambda r:r["name"])

def acquire(root,uuid):
    dest=root/"raw/esc50-research"
    with a.request(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1") as r:
        tree=json.load(r)
    if tree.get("truncated"): raise ValueError("Truncated source inventory")
    blobs={r["path"]:r for r in tree["tree"] if r["type"]=="blob"}
    def get(name):
        b=blobs[name]
        path=dest/name
        a.download_file(root,path,f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{name}",b["size"],lambda p:a.verify(p,b))
    a.storage(root,uuid,160*1024**2)
    get("meta/esc50.csv");get("LICENSE")
    rows=inventory(list(csv.DictReader((dest/"meta/esc50.csv").open())),blobs)
    def download(row):
        for attempt in range(3):
            try:
                get("audio/"+row["name"])
                return
            except (OSError,TimeoutError):
                if attempt==2: raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,rows))
    result={"repo":REPO,"revision":REVISION,"license":"CC BY-NC 3.0; ESC-10 CC BY 3.0; retain individual credits in LICENSE","redistribution":"not approved","rows":rows}
    (dest/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

def features(root,manifest):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    model=root/"weights/yamnet.tflite"; labels=root/"weights/yamnet_label_list.txt"
    for path,sha in ((model,MODEL_SHA),(labels,LABEL_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha: raise ValueError("Model SHA mismatch")
    labels=labels.read_text().splitlines()
    it=Interpreter(model_path=str(model),num_threads=1);it.allocate_tensors()
    inp=it.get_input_details()[0];out=it.get_output_details()[0]
    if len(labels)!=521 or np.prod(inp["shape"])!=15600 or np.prod(out["shape"])!=521:
        raise ValueError("Unexpected model shape")
    vectors=[]; matches=[]; timings=[]
    for r in manifest["rows"]:
        path=root/"raw/esc50-research/audio"/r["name"]
        if not a.verify(path,r): raise ValueError("Media failed verification")
        raw=subprocess.run(["ffmpeg","-v","error","-i",str(path),"-f","f32le","-ac","1","-ar","16000","pipe:1"],check=True,capture_output=True,timeout=15)
        x=np.frombuffer(raw.stdout,dtype="<f4")
        if len(x)!=80000 or not np.isfinite(x).all(): raise ValueError("Invalid 5-second audio")
        windows=[]
        for offset in range(0,len(x)-15600+1,7800):
            t=time.perf_counter();it.set_tensor(inp["index"],np.clip(x[offset:offset+15600],-1,1).reshape(inp["shape"]).astype(np.float32))
            it.invoke();v=it.get_tensor(out["index"]).ravel().copy();timings.append((time.perf_counter()-t)*1000)
            if not np.isfinite(v).all(): raise ValueError("Nonfinite score")
            windows.append(v)
        v=np.mean(windows,axis=0);vectors.append(v)
        matches.append(any(labels[i] in CLASSES[r["category"]] for i in np.argsort(v)[-5:]))
        if len(vectors)%40==0: print("Scored",len(vectors),flush=True)
    return np.stack(vectors),np.array(matches),timings

def train(vectors,rows):
    import numpy as np
    x=np.asarray(vectors,dtype=np.float64)
    y=np.array([LABELS.index(r["category"]) for r in rows])
    masks={s:np.array([r["split"]==s for r in rows]) for s in ("train","val","test")}
    tr,va,te=(masks[s] for s in ("train","val","test"))
    if not all(set(y[m])==set(range(len(LABELS))) for m in masks.values()): raise ValueError("Missing split classes")
    mean=x[tr].mean(0);scale=np.maximum(x[tr].std(0),.01)
    x=np.clip((x-mean)/scale,-10,10)
    onehot=np.eye(len(LABELS))[y]
    def predict(m,w,b): return (x[m]@w+b).argmax(1)
    def metrics(m,w,b):
        p=predict(m,w,b);t=y[m];cm=np.zeros((len(LABELS),len(LABELS)),int)
        np.add.at(cm,(t,p),1)
        return {"n":int(m.sum()),"accuracy":float((p==t).mean()),"recall_by_class":dict(zip(LABELS,(cm.diagonal()/cm.sum(1)).tolist())),"confusion_matrix":cm.tolist()}
    w=np.zeros((x.shape[1],len(LABELS)));b=np.zeros(len(LABELS))
    best=None
    for epoch in range(1,101):
        z=x[tr]@w+b;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
        g=(p-onehot[tr])/tr.sum()
        w-=.03*(x[tr].T@g+.1*w);b-=.03*g.sum(0)
        m=metrics(va,w,b)
        if best is None or m["accuracy"]>best[0]: best=(m["accuracy"],epoch,w.copy(),b.copy())
    _,epoch,w,b=best
    return {"selected_epoch":epoch,"validation":metrics(va,w,b),"held_out_fold5":metrics(te,w,b)},dict(mean=mean,scale=scale,weights=w,bias=b,labels=np.array(LABELS))

def main():
    import numpy as np
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--filesystem-uuid",required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--accept-research-terms",action="store_true");args=p.parse_args()
    if not args.accept_research_terms: p.error("Review dataset terms")
    root=args.root.resolve();a.storage(root,args.filesystem_uuid,160*1024**2)
    from .portable_video import safe_output
    output=safe_output(args.output)
    if not output.is_relative_to(root/"training-runs"): p.error("Output must be in dedicated training-runs")
    output.mkdir(parents=True,exist_ok=False)
    manifest=acquire(root,args.filesystem_uuid);v,m,t=features(root,manifest)
    metrics,weights=train(v,manifest["rows"])
    np.savez_compressed(output/"audio_candidate.npz",**weights)
    report={"status":"research_only_not_deployed","model_sha256":MODEL_SHA,"revision":REVISION,"classes":LABELS,"counts":dict(Counter(r["split"] for r in manifest["rows"])),"pretrained_top5_by_class":{c:float(m[[r["category"]==c for r in manifest["rows"]]].mean()) for c in LABELS},"median_window_ms":float(np.median(t)),"classifier":metrics,"limitations":"ESC-50 may overlap AudioSet pretraining; clip classes not evidence of threat. No real-world field validation; no production promotion."}
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report),flush=True)
if __name__=="__main__": main()
