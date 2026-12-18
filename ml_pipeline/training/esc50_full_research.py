"""Full ESC-50 environmental sound research benchmark; no actuation or deployment."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import wave
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .yamnet_research_benchmark import REVISION, MODEL_SHA, LABEL_SHA, REPO
from .acquire_airtlab import request
from .epoch_archive import archive_epoch, inspect

def inventory(rows):
    groups = {}
    counts = Counter()
    names = set()
    for r in rows:
        n, f, c, s = r["filename"], int(r["fold"]), r["category"], r["src_file"]
        if Path(n).name != n or n in names or not n.endswith(".wav") or f not in range(1,6):
            raise ValueError("Invalid inventory")
        names.add(n)
        groups.setdefault(s,set()).add(f)
        counts[c,f] += 1
    labels = sorted(set(r["category"] for r in rows))
    if len(rows) != 2000 or len(labels) != 50 or any(counts[c,f]!=8 for c in labels for f in range(1,6)):
        raise ValueError("Unexpected ESC-50 census")
    return labels, {s for s, folds in groups.items() if len(folds)>1}

def read_verified(z, prefix, path, index):
    b = z.read(prefix + path)
    item = index[path]
    if len(b)!=item["size"] or hashlib.sha1(("blob %d\0" % len(b)).encode()+b).hexdigest()!=item["sha"]:
        raise ValueError("Git blob integrity failure: "+path)
    return b

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--epochs",type=int,default=80)
    a=p.parse_args()
    if not 1<=a.workers<=16 or not 1<=a.epochs<=500:
        p.error("Out of bounds")
    import torch
    from scipy.signal import resample_poly
    from ai_edge_litert.interpreter import Interpreter
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    root=a.data.resolve()
    run=a.run.resolve()
    run.mkdir(parents=True,exist_ok=False)
    archive=root/"raw/esc50-full/esc50-pinned.zip.part"
    prefix=f"ESC-50-{REVISION}/"
    model=root/"weights/yamnet.tflite"
    label_path=root/"weights/yamnet_label_list.txt"
    for file,sha in [(model,MODEL_SHA),(label_path,LABEL_SHA)]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
            raise ValueError("Pretrained artifact mismatch")
    with request(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1") as r:
        tree=json.load(r)
    if tree.get("truncated"):
        raise ValueError("Incomplete Git inventory")
    index={x["path"]:x for x in tree["tree"] if x["type"]=="blob"}
    with zipfile.ZipFile(archive) as z:
        rows=list(csv.DictReader(io.StringIO(read_verified(z,prefix,"meta/esc50.csv",index).decode())))
        labels,cross_fold=inventory(rows)
        (run/"LICENSE.dataset").write_bytes(read_verified(z,prefix,"LICENSE",index))
        for r in rows:
            read_verified(z,prefix,"audio/"+r["filename"],index)
    counts=Counter(int(r["fold"]) for r in rows if r["src_file"] not in cross_fold)
    excluded=sum(r["src_file"] in cross_fold for r in rows)
    print(json.dumps({"verified_blobs":2000,"cross_fold_sources":len(cross_fold),"quarantined_cross_fold_clips":excluded,"remaining_fold_counts":dict(counts)}),flush=True)
    rows=[r for r in rows if int(r["fold"])!=5 and r["src_file"] not in cross_fold]
    for group in (lambda r:int(r["fold"])<=3,lambda r:int(r["fold"])==4):
        if set(r["category"] for r in rows if group(r)) != set(labels): raise ValueError("Missing class after quarantine")
    local=threading.local()
    def extract(r):
        if not hasattr(local,"it"):
            local.it=Interpreter(model_path=str(model),num_threads=1)
            local.it.allocate_tensors()
            local.z=zipfile.ZipFile(archive)
        it=local.it
        inp=it.get_input_details()[0];out=it.get_output_details()[0]
        if np.prod(inp["shape"])!=15600 or np.prod(out["shape"])!=521:
            raise ValueError("Unexpected YAMNet shape")
        with wave.open(io.BytesIO(read_verified(local.z,prefix,"audio/"+r["filename"],index))) as w:
            if (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())!=(1,2,44100,220500):
                raise ValueError("Unexpected audio format")
            x=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768
        x=resample_poly(x,160,441)
        windows=[]
        for off in range(0,len(x)-15600+1,7800):
            it.set_tensor(inp["index"],np.clip(x[off:off+15600],-1,1).reshape(inp["shape"]).astype(np.float32))
            it.invoke()
            windows.append(it.get_tensor(out["index"]).ravel().copy())
        v=np.concatenate([np.mean(windows,axis=0),np.max(windows,axis=0)])
        if not np.isfinite(v).all(): raise ValueError("Nonfinite features")
        return v
    vectors=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,v in enumerate(pool.map(extract,rows),1):
            vectors.append(v)
            if i%100==0: print(f"Extracted {i}/{len(rows)}",flush=True)
    x=torch.tensor(np.stack(vectors),dtype=torch.float32)
    y=torch.tensor([labels.index(r["category"]) for r in rows])
    tr=torch.tensor([int(r["fold"])<=3 for r in rows]); va=~tr
    mean=x[tr].mean(0); scale=x[tr].std(0).clamp_min(.01)
    x=((x-mean)/scale).clamp(-10,10)
    train=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x[tr],y[tr]),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
    net=torch.nn.Sequential(torch.nn.Linear(1042,128),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(128,50))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    loss=torch.nn.CrossEntropyLoss()
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    config={"source_commit":commit,"dataset_revision":REVISION,"model_sha256":MODEL_SHA,"labels":labels,"split_counts":{"train":int(tr.sum()),"validation":int(va.sum()),"quarantined_fold5":counts[5],"quarantined_cross_fold_clips":excluded},"test_evaluated":False}
    (run/"config.json").write_text(json.dumps(config,indent=2))
    best=-1
    for epoch in range(1,a.epochs+1):
        net.train()
        total=0.
        for xb,yb in train:
            opt.zero_grad(); l=loss(net(xb),yb); l.backward(); opt.step(); total+=float(l.item())*len(xb)
        net.eval()
        with torch.no_grad():
            pred=net(x[va]).argmax(1); cm=torch.bincount(y[va]*50+pred,minlength=2500).reshape(50,50)
            accuracy=float((pred==y[va]).float().mean())
            recall=cm.diag()/cm.sum(1).clamp_min(1)
        metrics={"n":int(va.sum()),"accuracy":accuracy,"macro_recall":float(recall.mean()),"recall_by_class":dict(zip(labels,recall.tolist())),"train_loss":total/int(tr.sum())}
        ckpt={"epoch":epoch,"model":net.state_dict(),"optimizer":opt.state_dict(),"mean":mean,"scale":scale,"config":config}
        tmp=run/"latest.tmp";torch.save(ckpt,tmp);os.replace(tmp,run/"latest.pt")
        snap=archive_epoch(run,run/"latest.pt",epoch,config,metrics)
        inspect(snap)
        print(json.dumps({"epoch":epoch,"validation_accuracy":accuracy,"macro_recall":metrics["macro_recall"],"train_loss":metrics["train_loss"]}),flush=True)
        if accuracy>best:
            best=accuracy
            selected=epoch
            (run/"selected.json").write_text(json.dumps({"epoch":selected,"validation":metrics,"test_evaluated":False,"deployment":"research_only_not_deployed"},indent=2))
    print(json.dumps({"status":"complete","selected_epoch":selected,"validation_accuracy":best,"test_evaluated":False}),flush=True)

if __name__=="__main__":
    main()
