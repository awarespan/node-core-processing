import copy,hashlib,json,random,time
from dataclasses import replace
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
from functools import partial
import numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset,DataLoader,Subset,WeightedRandomSampler
from ml_pipeline.training.unified_av_audio_sources import barkopedia_adapter,emotionalcanines_adapter,dogplay_growl_adapter
from ml_pipeline.training.unified_av_data import collate_av_samples
from ml_pipeline.training.unified_av_multitask import AWARESPANMultiTaskAV,masked_multitask_loss,save_checkpoint
D=Path("/mnt/awarespan-training-data/datasets/external"); O=Path("/mnt/awarespan-training-data/runs/awarespan/unified-audio-research-20261223-v2-balanced")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summ(c):
 s=c.sum(1);d=np.diag(c).astype(float);r=np.divide(d,s,out=np.zeros_like(d),where=s>0);p=np.divide(d,c.sum(0),out=np.zeros_like(d),where=c.sum(0)>0);f=np.divide(2*p*r,p+r,out=np.zeros_like(d),where=p+r>0);m=s>0
 return {"n":int(c.sum()),"accuracy":float(d.sum()/c.sum()) if c.sum() else None,"balanced_accuracy":float(r[m].mean()) if m.any() else None,"macro_f1":float(f[m].mean()) if m.any() else None}
def run(m,l,ts,opt=None):
 m.train(opt is not None);c={t.name:np.zeros((t.num_classes,t.num_classes),int) for t in ts};ls=defaultdict(float);ns=defaultdict(int);tot=0.;steps=0
 with (torch.enable_grad() if opt else torch.no_grad()):
  for b in l:
   z=m(b["audio_features"],b["video_frames"],b["audio_present"],b["video_present"]);loss,_=masked_multitask_loss(z,b,ts)
   if loss is None:continue
   if opt:opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
   tot+=float(loss.detach());steps+=1
   for t in ts:
    if t.name not in b["labels"]:continue
    mask=b["label_masks"][t.name].bool()&b["audio_present"]
    if not mask.any():continue
    y=b["labels"][t.name][mask].long();q=z[t.name][mask];v=F.cross_entropy(q,y);n=len(y);ls[t.name]+=float(v.detach())*n;ns[t.name]+=n
    c[t.name]+=torch.bincount(y*t.num_classes+q.argmax(1),minlength=t.num_classes**2).reshape(t.num_classes,t.num_classes).cpu().numpy()
 return {"loss":tot/max(steps,1),"tasks":{t.name:{**summ(c[t.name]),"loss":ls[t.name]/ns[t.name] if ns[t.name] else None} for t in ts}}
def main():
 random.seed(20261223);np.random.seed(20261223);torch.manual_seed(20261223);torch.set_num_threads(6)
 if O.exists():raise FileExistsError(O)
 O.mkdir(parents=True)
 b,bt=barkopedia_adapter(D/"barkopedia-dog-activity-environment-20261222");e,et=emotionalcanines_adapter(D/"barkopedia-dog-emotion-20261222");d,dt,dm=dogplay_growl_adapter()
 src=[("barkopedia",b,.65),("emotionalcanines",e,.25),("dogplay",d,.10)]
 ts=[]
 class_counts={}
 for task in bt+et+dt:
  ds=next(ds for name,ds,_ in src
           if any((task.name in row) or
                  (task.name=="dogplay_growl_sound" and "target" in row) for row in ds.rows))
  label_key="target" if task.name=="dogplay_growl_sound" else task.name
  labels=[int(row[label_key]) for row in ds.rows
          if row["split"]=="train" and bool(row.get(task.name+"_valid",True))]
  counts=np.bincount(labels,minlength=task.num_classes)
  if (counts==0).any(): raise ValueError(f"training partition is missing a class for {task.name}: {counts.tolist()}")
  weights_for_task=np.sqrt(len(labels)/(task.num_classes*counts.astype(float)))
  weights_for_task=np.minimum(weights_for_task,4.0)
  weights_for_task=weights_for_task/weights_for_task.mean()
  class_counts[task.name]={"counts":counts.tolist(),"weights":weights_for_task.round(6).tolist()}
  ts.append(replace(task,class_weights=tuple(float(x) for x in weights_for_task)))
 ts=tuple(ts)
 idx={s:{n:[] for n,_,_ in src} for s in ("train","val","test")};grp={};weights=[]
 for name,ds,w in src:
  for i,r in enumerate(ds.rows):
   s=r["split"];p=Path(r.get("path",r.get("audio")))
   if not p.is_file() or p.stat().st_size<128:raise FileNotFoundError(p)
   g="dogplay:"+str(r["dog_id"]) if name=="dogplay" else r["source_group"]
   if grp.setdefault(g,s)!=s:raise ValueError("group leakage "+g)
   idx[s][name].append(i)
 parts={s:[] for s in idx};summary={}
 for name,ds,w in src:
  tr,va,te=(idx[s][name] for s in ("train","val","test"));summary[name]={"total":len(ds),"train":len(tr),"val":len(va),"test":len(te)}
  if tr:parts["train"].append(Subset(ds,tr));weights.extend([w/len(tr)]*len(tr))
  if va:parts["val"].append(Subset(ds,va))
  if te:parts["test"].append(Subset(ds,te))
 tr=ConcatDataset(parts["train"]);va=ConcatDataset(parts["val"]);te=ConcatDataset(parts["test"]) if parts["test"] else None
 sm=WeightedRandomSampler(torch.tensor(weights,dtype=torch.double),len(tr),replacement=True,generator=torch.Generator().manual_seed(20261223))
 coll=partial(collate_av_samples,audio_shape=(1,64,128),video_shape=(3,4,16,16));kw={"batch_size":32,"num_workers":4,"collate_fn":coll,"persistent_workers":True}
 tl=DataLoader(tr,sampler=sm,**kw);vl=DataLoader(va,shuffle=False,**kw);xl=DataLoader(te,shuffle=False,**kw) if te else None
 m=AWARESPANMultiTaskAV(ts,hidden_dim=64,attention_heads=4);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
 root=D/"barkopedia-dog-activity-environment-20261222";manifest={"started":datetime.now(timezone.utc).isoformat(),"counts":summary,"dogplay":dm,"tasks":[t.__dict__ for t in ts],"source_licenses":{"barkopedia":"MIT; project research-only by policy","emotionalcanines":"CC BY-NC-SA 4.0; non-commercial, attribution and ShareAlike","dog_play_pant":"CC BY-NC 4.0 conservative pending clarification"},"class_balance":class_counts,"checksums":{k:sha(v) for k,v in {"train_csv":root/"train/train_label.csv","val_csv":root/"validation/valid_labels.csv","zip1":root/"train/split1.zip","zip2":root/"train/split2.zip"}.items()},"group_split":"passed by clip ID/dog ID; Barkopedia/EmotionalCanines uploader identity unavailable","research_only":True,"deployment_eligible":False,"video_trained":False,"fusion_trained":False,"threat_head_trained":False}
 (O/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
 best=-1.;state=None;be=0;rows=[]
 print(json.dumps({"event":"start","train":len(tr),"val":len(va),"test":len(te) if te else 0}),flush=True)
 for ep in range(1,7):
  t=time.monotonic();a=run(m,tl,ts,opt);v=run(m,vl,ts);scores=[x["balanced_accuracy"] for x in v["tasks"].values() if x["balanced_accuracy"] is not None];score=float(np.mean(scores)) if scores else -1.
  row={"epoch":ep,"seconds":time.monotonic()-t,"train":a,"val":v,"mean_val_bacc":score};rows.append(row)
  if score>best:best=score;be=ep;state=copy.deepcopy(m.state_dict())
  print(json.dumps({"event":"epoch","epoch":ep,"seconds":row["seconds"],"train_loss":a["loss"],"val_loss":v["loss"],"val_mean_bacc":score,"val":v["tasks"]}),flush=True)
 m.load_state_dict(state);save_checkpoint(m,O/"best_audio_branch.pt",{"best_epoch":be,"validation_bacc":best,"research_only":True,"deployment_eligible":False,"video_trained":False,"fusion_trained":False})
 test=run(m,xl,ts) if xl else {};report={"epochs":rows,"best_epoch":be,"best_val_bacc":best,"test":test,"checkpoint":str(O/"best_audio_branch.pt"),"checkpoint_sha256":sha(O/"best_audio_branch.pt"),"research_only":True,"deployment_eligible":False}
 (O/"final_report.json").write_text(json.dumps(report,indent=2));print(json.dumps({"event":"complete","best_epoch":be,"best_val_bacc":best,"test":test,"checkpoint":str(O/"best_audio_branch.pt"),"sha256":report["checkpoint_sha256"]}),flush=True)
if __name__=="__main__":main()
