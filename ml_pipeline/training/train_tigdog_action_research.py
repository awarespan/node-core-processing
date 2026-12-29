import json,hashlib,random,time,cv2
from pathlib import Path
from collections import Counter
import numpy as np, torch
from scipy.io import loadmat
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from ultralytics import YOLO

D=Path('/mnt/awarespan-training-data/datasets/external/tigdog-2015')
OUT=Path('/mnt/awarespan-training-data/runs/awarespan/dog-action-tigdog-6class-20261220-r1')
POSE=Path('/mnt/awarespan-training-data/runs/awarespan/dog-pose/dog-pose-24kp-unfrozen-r2-20261220/weights/best.pt')
if not POSE.exists() or not (POSE.parent.parent/'experiment_report.json').exists(): POSE=Path('/mnt/awarespan-training-data/runs/awarespan/dog-pose/dog-pose-24kp-stanfordextra-research-20261220/weights/best.pt')
T=16
IDS={1:'walking',7:'running',3:'turning',2:'turning_head',4:'tilting_head',8:'jumping'}
CL=list(dict.fromkeys(IDS.values()))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def records():
 E=D/'extracted'; ranges=loadmat(E/'ranges/dog/ranges.mat')['ranges']; starts={int(x[0]):int(x[1]) for x in ranges}
 V=loadmat(E/'ranges/dog/dogsAll.mat')['videoIntervals']; out=[]
 for sid,s,e in V:
  sid,s,e=int(sid),int(s),int(e); p=E/'behaviors/dogBehaviors'/f'{sid:04d}.mat'
  if sid not in starts or not p.exists(): continue
  a=loadmat(p)['annotations']; ids=[]
  for j in range(s-1,min(e,a.shape[0])):
   z=np.asarray(a[j,0]).reshape(-1)
   if len(z): ids.append(int(z[0]))
  if not ids: continue
  label=Counter(ids).most_common(1)[0][0]
  if label not in IDS or e<=s: continue
  pos=np.linspace(s-1,e-1,T).round().astype(int)
  nums=starts[sid]+pos
  paths=[E/'dog'/f'{int(n):08d}.jpg' for n in nums]
  if all(x.exists() for x in paths): out.append({'sid':sid,'label':IDS[label],'paths':paths})
 return out
def split(rs):
 groups=sorted({r['sid'] for r in rs}); total=Counter(r['label'] for r in rs); best=None
 for seed in range(20000):
  q=groups.copy(); random.Random(seed).shuffle(q); nt=max(1,round(.20*len(q))); nv=max(1,round(.15*len(q)))
  te=set(q[:nt]); va=set(q[nt:nt+nv]); tr=set(q[nt+nv:]); parts=(tr,va,te)
  counts={name:Counter(r['label'] for r in rs if r['sid'] in part) for name,part in zip(('train','validation','test'),parts)}
  if any(counts['train'][c]<5 or counts['validation'][c]<1 or counts['test'][c]<2 for c in CL): continue
  target={'train':.65,'validation':.15,'test':.20}
  score=sum(abs(counts[n][c]/total[c]-target[n]) for n in target for c in CL)
  if best is None or score<best[0]: best=(score,parts,seed)
  if score<.45: break
 if best is None: raise RuntimeError('No shot-disjoint split with minimum class coverage')
 return *best[1],best[2]
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.g=nn.GRU(72,64,batch_first=True,bidirectional=True); self.h=nn.Sequential(nn.LayerNorm(128),nn.Dropout(.2),nn.Linear(128,len(CL)))
 def forward(self,x):
  _,h=self.g(x); return self.h(torch.cat((h[-2],h[-1]),1))
def main():
 if OUT.exists(): raise FileExistsError(OUT)
 if not (D/'EXTRACTION_READY').exists(): raise RuntimeError('TigDog frames not extracted')
 torch.set_num_threads(2); random.seed(43); np.random.seed(43); torch.manual_seed(43)
 rs=records(); print('INTERVALS',len(rs),Counter(r['label'] for r in rs),flush=True)
 flat=[str(p) for r in rs for p in r['paths']]
 model=YOLO(str(POSE)); feats=[]; valid=[]
 for base in range(0,len(flat),32):
  paths=flat[base:base+32]
  imgs=[cv2.imread(p) for p in paths]
  missing=[im is None for im in imgs]
  imgs=[im if im is not None else np.zeros((256,256,3),np.uint8) for im in imgs]
  for j,res in enumerate(model.predict(source=imgs,imgsz=256,batch=32,device='cpu',stream=False,verbose=False)):
   z=np.zeros((24,3),np.float32); ok=False
   if not missing[j] and res.keypoints is not None and res.boxes is not None and len(res.boxes):
    k=res.keypoints.data.cpu().numpy(); b=res.boxes.xyxy.cpu().numpy(); c=res.boxes.conf.cpu().numpy(); q=int(c.argmax())
    z=k[q].astype(np.float32); x1,y1,x2,y2=b[q]; w=max(float(x2-x1),2); h=max(float(y2-y1),2)
    z[:,0]=(z[:,0]-(x1+x2)/2)/w; z[:,1]=(z[:,1]-(y1+y2)/2)/h
    ok=int((z[:,2]>.05).sum())>=4
   feats.append(z.reshape(72)); valid.append(ok)
  if base % 320 == 0: print('POSE_BATCH',base,len(flat),'usable',sum(valid),flush=True)
 X=np.asarray(feats,np.float32).reshape(len(rs),T,72); cov=np.asarray(valid).reshape(len(rs),T).mean(1)
 keep=cov>=.5; rs=[r for r,k in zip(rs,keep) if k]; X=X[keep]
 CACHE=Path('/mnt/awarespan-training-data/artifacts/experiments/tigdog_pose_features_20261220.npz')
 np.savez_compressed(CACHE,X=X,sid=np.asarray([r['sid'] for r in rs]),labels=np.asarray([r['label'] for r in rs]))
 print('FEATURE_CACHE_SAVED',len(rs),X.shape,flush=True)
 if len(rs)<60: raise RuntimeError(f'too few usable intervals after pose extraction: {len(rs)}')
 y=np.asarray([CL.index(r['label']) for r in rs]); tr,va,te,seed=split(rs)
 ix=lambda part: np.asarray([i for i,r in enumerate(rs) if r['sid'] in part],dtype=int)
 it,iv,ie=ix(tr),ix(va),ix(te)
 assert not (tr & va or tr & te or va & te)
 X=torch.tensor(X); Y=torch.tensor(y).long()
 weights=torch.tensor(len(it)/(len(CL)*np.bincount(y[it],minlength=len(CL))),dtype=torch.float32)
 m=Net(); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
 dl=DataLoader(TensorDataset(X[it],Y[it]),batch_size=16,shuffle=True)
 best=-1; state=None; epbest=0; wait=0; hist=[]; start=time.time()
 for ep in range(1,61):
  m.train(); losses=[]
  for xx,yy in dl:
   loss=nn.functional.cross_entropy(m(xx),yy,weight=weights,label_smoothing=.02)
   opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step(); losses.append(float(loss.detach()))
  m.eval()
  with torch.no_grad(): pred=m(X[iv]).argmax(1).numpy()
  rec=[float((pred[y[iv]==c]==c).mean()) if np.any(y[iv]==c) else 0 for c in range(len(CL))]
  ba=float(np.mean(rec)); h={'epoch':ep,'loss':float(np.mean(losses)),'val_balanced_accuracy':ba}; hist.append(h); print('EPOCH',json.dumps(h),flush=True)
  if ba>best+1e-6: best=ba; epbest=ep; state={k:v.cpu().clone() for k,v in m.state_dict().items()}; wait=0
  else: wait+=1
  if wait>=10: break
 m.load_state_dict(state); m.eval()
 with torch.no_grad(): pred=m(X[ie]).argmax(1).numpy()
 cm=np.zeros((len(CL),len(CL)),int)
 for a,b in zip(y[ie],pred): cm[a,b]+=1
 rec=np.diag(cm)/np.maximum(cm.sum(1),1); prec=np.diag(cm)/np.maximum(cm.sum(0),1)
 OUT.mkdir(parents=True)
 torch.save({'state_dict':state,'classes':CL,'frames':T,'feature_dim':72,'pose_checkpoint_sha256':sha(POSE)},OUT/'candidate.pt')
 report={'status':'ORDINARY_DOG_ACTION_RESEARCH_NOT_THREAT_DETECTION','source':'TigDog v1.0, 100 YouTube dog shots','license':'non-commercial research only; source videos may be copyrighted','classes':CL,'intervals_used':len(rs),'split_by':'shot_id; no shot leakage','split_sizes':{'train':len(it),'validation':len(iv),'test':len(ie)},'best_epoch':epbest,'validation_balanced_accuracy':best,'test_accuracy':float((pred==y[ie]).mean()),'test_balanced_accuracy':float(rec.mean()),'test_recall':dict(zip(CL,rec.tolist())),'test_precision':dict(zip(CL,prec.tolist())),'confusion_matrix':cm.tolist(),'pose_checkpoint_sha256':sha(POSE),'checkpoint_sha256':sha(OUT/'candidate.pt'),'deployment':'NOT_DEPLOYED','history':hist,'seconds':time.time()-start}
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print('TIGDOG_ACTION_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
if __name__=='__main__': main()
