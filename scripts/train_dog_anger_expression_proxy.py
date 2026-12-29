#!/usr/bin/env python3
"""Research-only MobileNetV3 dog emotion proxy; never a threat-behaviour model."""
import argparse,hashlib,json,os,pathlib,random,time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
from torchvision import datasets,models,transforms
CLASSES=("angry","not_angry","uncertain")
MEAN=(0.485,0.456,0.406); STD=(0.229,0.224,0.225)
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()
def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    os.replace(tmp,path)
def metrics(model,loader,device):
    model.eval(); cm=np.zeros((3,3),dtype=np.int64)
    with torch.inference_mode():
        for x,y in loader:
            z=model(x.to(device)).argmax(1).cpu().numpy()
            for a,b in zip(y.numpy(),z): cm[int(a),int(b)]+=1
    recall=np.diag(cm)/np.maximum(cm.sum(1),1)
    precision=np.diag(cm)/np.maximum(cm.sum(0),1)
    return {"accuracy":float(np.trace(cm)/max(cm.sum(),1)),
        "balanced_accuracy":float(recall.mean()),
        "per_class":{CLASSES[i]:{"precision":float(precision[i]),"recall":float(recall[i]),"support":int(cm[i].sum())} for i in range(3)},
        "confusion_matrix":cm.tolist()}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=pathlib.Path,default=pathlib.Path("/mnt/awarespan-training-data/datasets/registered/dog-emotion-weak-proxy-v3"))
    ap.add_argument("--weights",type=pathlib.Path,default=pathlib.Path("/home/ubuntu/awarespan/data/weights/mobilenet_v3_small-047dcff4.pth"))
    ap.add_argument("--output",type=pathlib.Path,default=pathlib.Path("/mnt/awarespan-training-data/runs/awarespan/dog-anger-expression-weak-proxy-20261219-r1"))
    ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--patience",type=int,default=5)
    ap.add_argument("--batch",type=int,default=32); ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--threads",type=int,default=6); ap.add_argument("--max-minutes",type=int,default=90)
    a=ap.parse_args()
    if a.output.exists(): raise SystemExit("OUTPUT_EXISTS; refusing to overwrite")
    random.seed(20261219); np.random.seed(20261219); torch.manual_seed(20261219)
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    device=torch.device("cpu")
    train_tf=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.78,1.0)),
        transforms.RandomHorizontalFlip(),transforms.ColorJitter(.12,.12,.12,.04),
        transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    eval_tf=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
        transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    train=datasets.ImageFolder(a.data/"images/train",transform=train_tf)
    val=datasets.ImageFolder(a.data/"images/validation",transform=eval_tf)
    assert train.classes==list(CLASSES) and val.classes==list(CLASSES)
    assert len(train)>1000 and len(val)>100
    counts=np.bincount(train.targets,minlength=3)
    sample_weights=[1.0/counts[y] for y in train.targets]
    sampler=WeightedRandomSampler(sample_weights,len(sample_weights),replacement=True)
    common={"num_workers":a.workers,"pin_memory":False,"persistent_workers":a.workers>0}
    train_loader=DataLoader(train,batch_size=a.batch,sampler=sampler,**common)
    val_loader=DataLoader(val,batch_size=a.batch,shuffle=False,**common)
    model=models.mobilenet_v3_small(weights=None)
    model.classifier[3]=nn.Linear(model.classifier[3].in_features,3)
    state=torch.load(a.weights,map_location="cpu",weights_only=True)
    current=model.state_dict()
    matched={k:v for k,v in state.items() if k in current and current[k].shape==v.shape}
    model.load_state_dict(matched,strict=False)
    assert len(matched)>=240, f"Too few pretrained tensors loaded: {len(matched)}"
    model.to(device)
    optimizer=torch.optim.AdamW([{"params":model.features.parameters(),"lr":5e-5},
        {"params":model.classifier.parameters(),"lr":5e-4}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=2)
    criterion=nn.CrossEntropyLoss()
    a.output.mkdir(parents=True)
    (a.output/"epochs").mkdir()
    cfg={"dataset":str(a.data),"dataset_manifest_sha256":sha(a.data/"manifest.json"),
        "weights":str(a.weights),"weights_sha256":sha(a.weights),"classes":list(CLASSES),
        "class_counts_train":counts.tolist(),"class_to_idx":train.class_to_idx,
        "epochs":a.epochs,"patience":a.patience,"batch":a.batch,"workers":a.workers,
        "threads":a.threads,"device":"cpu","test_evaluated":False,
        "scope":"weak facial-emotion proxy only; not dog threat-behaviour"}
    atomic_json(a.output/"training_config.json",cfg)
    print("PREPARED",json.dumps(cfg,sort_keys=True),flush=True)
    history=[]; best=-1.0; selected=None; stale=0
    started=time.monotonic(); status="completed"
    for epoch in range(1,a.epochs+1):
        if (time.monotonic()-started)>a.max_minutes*60:
            status="time_limit"; break
        model.train(); loss_sum=0.0; seen=0
        for x,y in train_loader:
            x=x.to(device); y=y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y)
            loss.backward(); optimizer.step()
            loss_sum+=float(loss.item())*len(y); seen+=len(y)
        valm=metrics(model,val_loader,device)
        scheduler.step(valm["balanced_accuracy"])
        row={"epoch":epoch,"train_loss":loss_sum/max(seen,1),
             "validation":valm,"lr_features":optimizer.param_groups[0]["lr"],
             "lr_classifier":optimizer.param_groups[1]["lr"],
             "elapsed_seconds":round(time.monotonic()-started,1)}
        history.append(row)
        state={"state_dict":model.state_dict(),"epoch":epoch,
            "validation":valm,"classes":list(CLASSES),"config":cfg}
        ep=a.output/"epochs"/f"epoch-{epoch:03d}.pt"
        tmp=ep.with_suffix(".pt.tmp"); torch.save(state,tmp); os.replace(tmp,ep)
        if valm["balanced_accuracy"]>best:
            best=valm["balanced_accuracy"]; selected=epoch; stale=0
            cp=a.output/"candidate.pt"; tmp=cp.with_suffix(".pt.tmp")
            torch.save(state,tmp); os.replace(tmp,cp)
        else: stale+=1
        atomic_json(a.output/"progress.json",{"status":"running","completed_epoch":epoch,
            "selected_epoch":selected,"best_validation_balanced_accuracy":best,
            "history":history,"test_evaluated":False})
        print("EPOCH",epoch,"TRAIN_LOSS",round(row["train_loss"],4),
              "VAL_BAL_ACC",round(valm["balanced_accuracy"],4),
              "VAL_ACC",round(valm["accuracy"],4),"BEST",selected,flush=True)
        if stale>=a.patience:
            status="early_stopped"; break
    final={"status":status,"completed_epoch":len(history),"selected_epoch":selected,
        "best_validation_balanced_accuracy":best,"history":history,
        "test_evaluated":False,"deployment_eligible":False,
        "interpretation":"weak image-only facial emotion proxy; not a dog threat-behaviour model"}
    atomic_json(a.output/"progress.json",final)
    print("FINAL",json.dumps({k:final[k] for k in ("status","completed_epoch","selected_epoch","best_validation_balanced_accuracy","test_evaluated")}),flush=True)
if __name__=="__main__":
    main()
