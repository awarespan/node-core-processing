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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--epochs",type=int,default=80)
    a=p.parse_args()
    if not 1<=a.workers<=16 or not 1<=a.epochs<=500: p.error("Out of bounds")
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly
    from ai_edge_litert.interpreter import Interpreter
    import torch
    torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.manual_seed(42)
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
    allowed=[r for r in rows if re.fullmatch(r"https?://creativecommons.org/(licenses/by/|publicdomain/zero/)[0-9.]+/?",info[r["fname"]]["license"])]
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
        it=local.it;inp=it.get_input_details()[0];out=it.get_output_details()[0]
        if np.prod(inp["shape"])!=15600 or np.prod(out["shape"])!=521:raise ValueError("Unexpected YAMNet shape")
        x,rate=sf.read(io.BytesIO(data),dtype="float32",always_2d=True)
        if not 8000<=rate<=192000 or not 0<len(x)<=rate*120 or not np.isfinite(x).all():raise ValueError("Unexpected decoded audio: "+key)
        divisor=math.gcd(rate,16000)
        x=resample_poly(x.mean(axis=1),16000//divisor,rate//divisor)
        if len(x)<15600:x=np.pad(x,(0,15600-len(x)))
        starts=np.arange(0,len(x)-15600+1,7800)
        if len(starts)>24:starts=starts[np.linspace(0,len(starts)-1,24,dtype=int)]
        windows=[]
        for start in starts:
            it.set_tensor(inp["index"],np.clip(x[start:start+15600],-1,1).reshape(inp["shape"]).astype(np.float32))
            it.invoke();windows.append(it.get_tensor(out["index"]).ravel().copy())
        v=np.concatenate([np.mean(windows,axis=0),np.max(windows,axis=0)])
        if not np.isfinite(v).all():raise ValueError("Nonfinite features")
        return key,v,hashlib.sha256(data).hexdigest()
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
    config={"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"dataset_revision":manifest["revision"],"model_sha256":MODEL_SHA,"labels":labels,"train":int(tr.sum()),"val":int(va.sum()),"cross_split_duplicate_clips":len(seen & set(selected))-len(keys),"test_evaluated":False,"license_filter":"CC BY/CC0; attribution retained in source metadata"}
    (run/"config.json").write_text(json.dumps(config,indent=2))
    best=-1.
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
        if macro>best:
            best=macro;selected_epoch=epoch
            (run/"selected.json").write_text(json.dumps({"epoch":epoch,"validation":metrics,"test_evaluated":False,"deployment":"research_only_not_deployed"},indent=2))
    print(json.dumps({"status":"complete","selected_epoch":selected_epoch,"validation_macro_ap":best,"test_evaluated":False}),flush=True)
if __name__=="__main__":main()
