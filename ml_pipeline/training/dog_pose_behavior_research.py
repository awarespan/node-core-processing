import csv,json,hashlib,random,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
R=Path('/mnt/awarespan-training-data/datasets/registered/prs-dog-skeletons-ccby4-v1')
O=Path('/mnt/awarespan-training-data/runs/awarespan/dog-pose-behavior-5class-20261219-r1')
C=['eating_drinking','lying_sleeping','sitting','standing','walking_run'];T=32
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def groups(rows):
 p={}
 def f(x):
  p.setdefault(x,x)
  if p[x]!=x:p[x]=f(p[x])
  return p[x]
 for r in rows:
  a,b='d'+r['dog_id'],'v'+r['source_video_id'];x,y=f(a),f(b)
  if x!=y:p[y]=x
 return np.array([f('d'+r['dog_id']) for r in rows])
def feature(r):
 with np.load(R/'data/skeletons_generated'/('dog_'+r['clip_id']+'.npz'),allow_pickle=False) as z:
  s=z['skeletons'][1].astype('f');b=z['boxes'][1].astype('f')
 ix=np.where((s[:,:,2]>.05).sum(1)>=4)[0]
 if len(ix)<2:raise ValueError('no keypoints '+r['clip_id'])
 s=s[ix];b=b[ix];q=np.linspace(0,len(s)-1,T);lo=q.astype(int);hi=np.ceil(q).astype(int);a=(q-lo)[:,None,None]
 s=s[lo]*(1-a)+s[hi]*a;b=b[lo]*(1-a[:,:,0])+b[hi]*a[:,:,0]
 x1,y1,x2,y2=[b[:,i] for i in range(4)];w=np.maximum(x2-x1,2);h=np.maximum(y2-y1,2)
 x=(s[:,:,0]-(x1+x2)[:,None]/2)/w[:,None];y=(s[:,:,1]-(y1+y2)[:,None]/2)/h[:,None]
 return np.stack((x,y,np.clip(s[:,:,2],0,1)),-1).reshape(T,51).astype('f')
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.g=nn.GRU(51,48,batch_first=True,bidirectional=True);self.h=nn.Sequential(nn.LayerNorm(96),nn.Dropout(.2),nn.Linear(96,5))
 def forward(self,x):
  _,h=self.g(x);return self.h(torch.cat((h[-2],h[-1]),1))
def main():
 if O.exists():raise FileExistsError(O)
 torch.set_num_threads(1);random.seed(42);np.random.seed(42);torch.manual_seed(42)
 rows=[r for r in csv.DictReader((R/'dog_behavior_clips.csv').open()) if r['valid']=='1' and r['behavior_label'] in C]
 if len(rows)!=170:raise ValueError(f'rows={len(rows)}')
 y=np.array([C.index(r['behavior_label']) for r in rows]);g=groups(rows);keys=list(set(g));parts=None
 for seed in range(5000):
  q=keys.copy();random.Random(seed).shuffle(q);te=[];va=[]
  for k in q:
   if len(te)<.16*len(y):te.extend(np.where(g==k)[0])
  used=set(g[te])
  for k in q:
   if k not in used and len(va)<.16*len(y):va.extend(np.where(g==k)[0])
  tr=np.array(sorted(set(range(len(y)))-set(te)-set(va)));va=np.array(va);te=np.array(te)
  if all(len(set(y[z]))==5 for z in (tr,va,te)):parts=(tr,va,te,seed);break
 if parts is None:raise RuntimeError('no group split with all classes')
 tr,va,te,seed=parts
 assert not(set(g[tr])&set(g[va]) or set(g[tr])&set(g[te]) or set(g[va])&set(g[te]))
 print('SPLITS',[(len(x),len(set(g[x])),np.bincount(y[x],minlength=5).tolist()) for x in (tr,va,te)
],flush=True)
 X=torch.tensor(np.stack([feature(r) for r in rows]));Y=torch.tensor(y).long()
 weights=torch.tensor(len(tr)/(5*np.bincount(y[tr],minlength=5)),dtype=torch.float32)
 m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);dl=DataLoader(TensorDataset(X[tr],Y[tr]),batch_size=16,shuffle=True)
 best=-1;state=None;be=0;wait=0;hist=[];start=time.time()
 for ep in range(1,51):
  m.train();losses=[]
  for xx,yy in dl:
   loss=nn.functional.cross_entropy(m(xx),yy,weight=weights,label_smoothing=.03);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
  m.eval()
  with torch.no_grad():pred=m(X[va]).argmax(1).numpy()
  rec=[float((pred[y[va]==c]==c).mean()) for c in range(5)];ba=float(np.mean(rec));h={'epoch':ep,'train_loss':float(np.mean(losses)),'val_accuracy':float((pred==y[va]).mean()),'val_balanced_accuracy':ba,'recall':dict(zip(C,rec))};hist.append(h);print('EPOCH',json.dumps(h),flush=True)
  if ba>best+1e-6:best=ba;be=ep;state={k:v.cpu().clone() for k,v in m.state_dict().items()};wait=0
  else:wait+=1
  if wait>=8:break
 O.mkdir(parents=True);m.load_state_dict(state);torch.save({'state_dict':state,'classes':C,'frames':T},O/'candidate.pt');m.eval()
 with torch.no_grad():pred=m(X[te]).argmax(1).numpy()
 cm=np.zeros((5,5),int)
 for a,b in zip(y[te],pred):cm[a,b]+=1
 recall=np.diag(cm)/cm.sum(1);precision=np.divide(np.diag(cm),cm.sum(0),out=np.zeros(5),where=cm.sum(0)>0)
 report={'status':'ordinary_behaviour_baseline_not_threat_detection','classes':C,'seed':seed,'split_sizes':[len(x) for x in (tr,va,te)],'best_epoch':be,'validation_balanced_accuracy':best,'test_accuracy':float((pred==y[te]).mean()),'test_balanced_accuracy':float(recall.mean()),'test_recall':dict(zip(C,recall.tolist())),'test_precision':dict(zip(C,precision.tolist())),'confusion_matrix':cm.tolist(),'history':hist,'manifest_sha256':digest(R/'dog_behavior_clips.csv'),'checkpoint_sha256':digest(O/'candidate.pt'),'seconds':time.time()-start,'deployment':'not_deployed'}
 (O/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('DOG_BEHAVIOR_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
if __name__=='__main__':main()
