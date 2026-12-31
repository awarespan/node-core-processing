"""FSD50K multilabel environmental sound research, dev-only and uploader-disjoint."""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .epoch_archive import archive_epoch, inspect
from .yamnet_research_benchmark import MODEL_SHA, LABEL_SHA


class ValidationEarlyStop:
    def __init__(self, patience):
        self.patience=int(patience)
        self.best=float("-inf")
        self.best_epoch=None
        self.stale_epochs=0

    def update(self, value, epoch):
        if float(value)>self.best:
            self.best=float(value); self.best_epoch=int(epoch); self.stale_epochs=0
            return True,False
        self.stale_epochs+=1
        return False,self.stale_epochs>=self.patience


def license_allowed(value, allow_noncommercial=False):
    pattern = r"https?://creativecommons.org/(licenses/(by|by-nc)/|publicdomain/zero/)[0-9.]+/?" if allow_noncommercial else r"https?://creativecommons.org/(licenses/by/|publicdomain/zero/)[0-9.]+/?"
    return bool(re.fullmatch(pattern, value or ""))

def extract_clip_embedding(data, interpreter):
    """Sample at most 24 evenly spaced windows, including clips up to 600s."""
    import soundfile as sf
    from scipy.signal import resample_poly
    inp=interpreter.get_input_details()[0]; out=interpreter.get_output_details()[0]
    if np.prod(inp["shape"])!=15600 or np.prod(out["shape"])!=521:
        raise ValueError("Unexpected YAMNet shape")
    windows=[]
    with sf.SoundFile(io.BytesIO(data)) as audio:
        rate=int(audio.samplerate); frames=int(len(audio))
        if not 8000<=rate<=192000 or frames<=0 or frames>rate*600:
            raise ValueError("Unexpected decoded audio duration/sample rate")
        total=int(round(frames*16000/rate)); last=max(0,total-15600)
        count=min(24,max(1,int(last//7800)+1))
        starts=np.linspace(0,last,count,dtype=np.int64)
        divisor=math.gcd(rate,16000); source_window=int(math.ceil(15600*rate/16000))
        for start in starts:
            original=max(0,int(math.floor(int(start)*rate/16000))-64)
            offset=max(0,int(round(int(start)-original*16000/rate)))
            audio.seek(original)
            chunk=audio.read(min(frames-original,source_window+132),dtype="float32",always_2d=True)
            if chunk.size==0 or not np.isfinite(chunk).all(): raise ValueError("Invalid audio samples")
            resampled=resample_poly(chunk.mean(axis=1),16000//divisor,rate//divisor)
            window=resampled[offset:offset+15600]
            if len(window)<15600: window=np.pad(window,(0,15600-len(window)))
            else: window=window[:15600]
            if not np.isfinite(window).all(): raise ValueError("Nonfinite audio window")
            interpreter.set_tensor(inp["index"],np.clip(window,-1,1).reshape(inp["shape"]).astype(np.float32))
            interpreter.invoke(); windows.append(interpreter.get_tensor(out["index"]).ravel().copy())
    vector=np.concatenate([np.mean(windows,axis=0),np.max(windows,axis=0)])
    if not np.isfinite(vector).all(): raise ValueError("Nonfinite features")
    return vector

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--epochs",type=int,default=80)
    p.add_argument("--patience",type=int,default=8)
    p.add_argument("--allow-noncommercial",action="store_true",help="Include CC BY-NC clips; resulting model remains non-commercial research only.")
    a=p.parse_args()
    if not 1<=a.workers<=16 or not 1<=a.epochs<=500 or not 1<=a.patience<=100: p.error("Out of bounds")
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly
    from ai_edge_litert.interpreter import Interpreter
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(42)
    root=a.data.resolve();run=a.run.resolve();run.mkdir(parents=True,exist_ok=False)
    dataset=root/"raw/fsd50k-mirror"
    manifest=json.loads((dataset/"intake_manifest.json").read_text())
    for f in manifest["files"]:
        path=(dataset/f["path"]).resolve()
        if not path.is_relative_to(dataset) or not path.is_file() or path.stat().st_size!=f["size"]: raise ValueError("Incomplete intake")
        h=hashlib.sha256() if f.get("lfs") else hashlib.sha1()
        if not f.get("lfs"): h.update(("blob %d\0"%f["size"]).encode())
        with path.open("rb") as stream:
            while block:=stream.read(1024*1024):h.update(block)
        if h.hexdigest()!=(f["lfs"]["oid"] if f.get("lfs") else f["oid"]): raise ValueError("Intake checksum mismatch")
    rows=list(csv.DictReader((dataset/"ground_truth/dev.csv").open()))
    info=json.loads((dataset/"metadata/dev_clips_info_FSD50K.json").read_text())
    labels=sorted(set(l for r in rows for l in r["labels"].split(",")))
    if len(rows)!=40966 or len(labels)!=200 or len(set(r["fname"] for r in rows))!=len(rows):raise ValueError("Unexpected dataset census")
    allowed=[r for r in rows if license_allowed(info[r["fname"]]["license"],a.allow_noncommercial)]
    groups=collections.defaultdict(set)
    for r in allowed:
        if r["split"] not in ("train","val"): raise ValueError("Unexpected split")
        groups[info[r["fname"]]["uploader"]].add(r["split"])
    selected={r["fname"]:r for r in allowed if len(groups[info[r["fname"]]["uploader"]])==1}
    counts=dict(collections.Counter(r["split"] for r in selected.values()))
    if min(counts.values())<1000:raise ValueError("Insufficient clean data")
    (run/"eligible_clips.json").write_text(json.dumps([{"fname":r["fname"],"split":r["split"],"labels":r["labels"],"license":info[r["fname"]]["license"]} for r in selected.values()]))
    model=root/"weights/yamnet.tflite"
    for path,sha in [(model,MODEL_SHA),(root/"weights/yamnet_label_list.txt",LABEL_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError("Model mismatch")
    print(json.dumps({"eligible":counts,"labels":len(labels),"excluded_license":len(rows)-len(allowed),"excluded_uploader_overlap":len(allowed)-len(selected)}),flush=True)
    local=threading.local()
    def feature(pair):
        key,data=pair
        if not hasattr(local,"it"):
            local.it=Interpreter(model_path=str(model),num_threads=1);local.it.allocate_tensors()
        vector=extract_clip_embedding(data,local.it)
        return key,vector,hashlib.sha256(data).hexdigest()
    seen=set();keys=[];vectors=[];hashes=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for shard in sorted((dataset/"data").glob("dev-*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=128,columns=["name","audio"]):
                jobs=[]
                for item in batch.to_pylist():
                    m=re.fullmatch(r"dev_audio/([0-9]+)_0\.ogg",item["name"])
                    if not m or m[1] in seen:raise ValueError("Duplicate or unexpected audio name")
                    key=m[1];seen.add(key)
                    if key in selected:jobs.append((key,item["audio"]))
                for key,v,h in pool.map(feature,jobs):
                    keys.append(key);vectors.append(v);hashes.append(h)
            print(json.dumps({"shard":shard.name,"extracted":len(keys),"scanned":len(seen)}),flush=True)
    if seen!=set(r["fname"] for r in rows) or set(keys)!=set(selected):raise ValueError("Audio/metadata mismatch")
    # Quarantine exact duplicate compressed recordings with conflicting splits.
    cross=collections.defaultdict(set)
    for k,h in zip(keys,hashes):cross[h].add(selected[k]["split"])
    keep=[i for i,h in enumerate(hashes) if len(cross[h])==1]
    keys=[keys[i] for i in keep];vectors=np.stack([vectors[i] for i in keep])
    np.savez_compressed(run/"features.npz",keys=np.array(keys),vectors=vectors)
    x=torch.tensor(vectors,dtype=torch.float32)
    y=torch.zeros((len(keys),len(labels)))
    label_index={l:i for i,l in enumerate(labels)}
    for i,k in enumerate(keys):
        y[i,[label_index[l] for l in selected[k]["labels"].split(",")]]=1
    tr=torch.tensor([selected[k]["split"]=="train" for k in keys]);va=~tr
    mean=x[tr].mean(0);scale=x[tr].std(0).clamp_min(.01);x=((x-mean)/scale).clamp(-10,10)
    pos=y[tr].sum(0)
    weights=((int(tr.sum())-pos)/pos.clamp_min(1)).sqrt().clamp(1,10)
    net=torch.nn.Sequential(torch.nn.Linear(1042,256),torch.nn.LayerNorm(256),torch.nn.ReLU(),torch.nn.Dropout(.25),torch.nn.Linear(256,200))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    loss=torch.nn.BCEWithLogitsLoss(pos_weight=weights)
    train=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x[tr],y[tr]),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(42))
    config={"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"dataset_revision":manifest["revision"],"model_sha256":MODEL_SHA,"labels":labels,"train":int(tr.sum()),"val":int(va.sum()),"cross_split_duplicate_clips":len(seen & set(selected))-len(keys),"test_evaluated":False,"license_filter":"CC BY/CC0/CC BY-NC (non-commercial only)" if a.allow_noncommercial else "CC BY/CC0; attribution retained in source metadata"}
    (run/"config.json").write_text(json.dumps(config,indent=2))
    best=-1.;stopper=ValidationEarlyStop(a.patience)
    supported=(y[va].sum(0)>0)&(y[va].sum(0)<int(va.sum()))&(pos>0)
    if not supported.any():raise ValueError("No supported validation targets")
    for epoch in range(1,a.epochs+1):
        net.train();total=0.
        for xb,yb in train:
            opt.zero_grad();l=loss(net(xb),yb);l.backward();opt.step();total+=float(l.item())*len(xb)
        net.eval()
        with torch.no_grad():
            scores=net(x[va]).sigmoid();target=y[va]
            order=scores.argsort(0,descending=True);truth=target.gather(0,order)
            precision=truth.cumsum(0)/torch.arange(1,len(truth)+1)[:,None]
            ap=(precision*truth).sum(0)/truth.sum(0).clamp_min(1)
            macro=float(ap[supported].mean())
        metrics={"n":int(va.sum()),"macro_average_precision":macro,"supported_labels":int(supported.sum()),"train_loss":total/int(tr.sum()),"average_precision_by_label":{labels[i]:float(ap[i]) for i in range(len(labels)) if supported[i]}}
        tmp=run/"latest.tmp";torch.save({"epoch":epoch,"model":net.state_dict(),"optimizer":opt.state_dict(),"mean":mean,"scale":scale,"config":config},tmp);os.replace(tmp,run/"latest.pt")
        inspect(archive_epoch(run,run/"latest.pt",epoch,config,metrics))
        print(json.dumps({"epoch":epoch,"validation_macro_ap":macro,"train_loss":metrics["train_loss"]}),flush=True)
        improved,should_stop=stopper.update(macro,epoch)
        if improved:
            best=macro;selected_epoch=epoch
            (run/"selected.json").write_text(json.dumps({"epoch":epoch,"validation":metrics,"test_evaluated":False,"deployment":"research_only_not_deployed"},indent=2))
        if should_stop:
            print(json.dumps({"status":"early_stop","epoch":epoch,"selected_epoch":selected_epoch,"patience":a.patience}),flush=True)
            break
    final={"status":"PILOT_COMPLETED_VALIDATION_ONLY","epochs_run":epoch,"requested_epochs":a.epochs,"selected_epoch":selected_epoch,"validation_macro_average_precision":best,"train_clips":int(tr.sum()),"validation_clips":int(va.sum()),"license_filter":config["license_filter"],"test_evaluated":False,"deployment":"research_only_not_deployed"}
    (run/"report.json").write_text(json.dumps(final,indent=2))
    print(json.dumps({"status":"complete","epochs_run":epoch,"requested_epochs":a.epochs,"selected_epoch":selected_epoch,"validation_macro_ap":best,"test_evaluated":False}),flush=True)
if __name__=="__main__":main()
