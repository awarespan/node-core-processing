import csv,json,hashlib,random,time
from pathlib import Path
import numpy as np,torch
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
R=Path('/mnt/awarespan-training-data/datasets/external/prs-group28-dog-behaviour')
O=Path('/mnt/awarespan-training-data/runs/awarespan/dog-pose-behavior-6class-20261220-r1')
C=['eating_drinking','lying_sleeping','sitting','standing','walking_run','playing_alone'];T=32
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
 conf=np.clip(s[:,:,2],0,1); dx=np.diff(x,axis=0,prepend=x[:1]); dy=np.diff(y,axis=0,prepend=y[:1]); return np.stack((x,y,conf,dx,dy),-1).reshape(T,85).astype('f')
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.g=nn.GRU(85,64,batch_first=True,bidirectional=True);self.h=nn.Sequential(nn.LayerNorm(128),nn.Dropout(.25),nn.Linear(128,len(C)))
 def forward(self,x):
  _,h=self.g(x);return self.h(torch.cat((h[-2],h[-1]),1))
def main():
 if O.exists():raise FileExistsError(O)
 torch.set_num_threads(1);random.seed(42);np.random.seed(42);torch.manual_seed(42)
 rows=[r for r in csv.DictReader((R/'data/dog_behavior/dog_behavior_clips.csv').open()) if r['valid']=='1' and r['behavior_label'] in C and (R/'data/skeletons_generated'/('dog_'+r['clip_id']+'.npz')).exists()]
 if len(rows)<160:raise ValueError(f'insufficient valid skeleton clips: {len(rows)}')
 y=np.array([C.index(r['behavior_label']) for r in rows]);g=groups(rows);keys=sorted(set(g));best=None
 total=np.bincount(y,minlength=len(C))
 for seed in range(30000):
  q=keys.copy();random.Random(seed).shuffle(q);nt=max(1,round(.20*len(q)));nv=max(1,round(.20*len(q)))
  tg=set(q[:nt]);vg=set(q[nt:nt+nv]);rg=set(q[nt+nv:])
  tr=np.flatnonzero(np.isin(g,list(rg)));va=np.flatnonzero(np.isin(g,list(vg)));te=np.flatnonzero(np.isin(g,list(tg)))
  counts=[np.bincount(y[z],minlength=len(C)) for z in (tr,va,te)]
  if any(counts[0][i]<5 or counts[1][i]<2 or counts[2][i]<2 for i in range(len(C))):continue
  score=sum(abs(counts[k][i]/total[i]-target) for k,target in enumerate((.60,.20,.20)) for i in range(len(C)))
  if best is None or score<best[0]:best=(score,tr,va,te,seed,rg,vg,tg)
  if score<.30:break
 if best is None:raise RuntimeError('No shot-disjoint six-class split meets minimum class coverage')
 _,tr,va,te,seed,rg,vg,tg=best
 assert not(rg&vg or rg&tg or vg&tg)
 print('SPLITS',[(len(z),len(set(g[z])),np.bincount(y[z],minlength=len(C)).tolist()) for z in (tr,va,te)],'seed',seed,flush=True)
 X=torch.tensor(np.stack([feature(r) for r in rows]));Y=torch.tensor(y).long()
 weights=torch.tensor(len(tr)/(len(C)*np.bincount(y[tr],minlength=len(C))),dtype=torch.float32)
 m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);dl=DataLoader(TensorDataset(X[tr],Y[tr]),batch_size=16,shuffle=True)
 best=-1;state=None;be=0;wait=0;hist=[];start=time.time()
 for ep in range(1,51):
  m.train();losses=[]
  for xx,yy in dl:
   loss=nn.functional.cross_entropy(m(xx),yy,weight=weights,label_smoothing=.03);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
  m.eval()
  with torch.no_grad():pred=m(X[va]).argmax(1).numpy()
  rec=[float((pred[y[va]==c]==c).mean()) for c in range(len(C))];ba=float(np.mean(rec));h={'epoch':ep,'train_loss':float(np.mean(losses)),'val_accuracy':float((pred==y[va]).mean()),'val_balanced_accuracy':ba,'recall':dict(zip(C,rec))};hist.append(h);print('EPOCH',json.dumps(h),flush=True)
  if ba>best+1e-6:best=ba;be=ep;state={k:v.cpu().clone() for k,v in m.state_dict().items()};wait=0
  else:wait+=1
  if wait>=8:break
 O.mkdir(parents=True);m.load_state_dict(state);save_file({k:v.contiguous() for k,v in state.items()},str(O/'candidate.safetensors'));(O/'model_metadata.json').write_text(json.dumps({'classes':C,'frames':T,'feature_dim':85,'architecture':'bidirectional-GRU-64'} ,indent=2)+'\n');m.eval()
 with torch.no_grad():pred=m(X[te]).argmax(1).numpy()
 cm=np.zeros((len(C),len(C)),int)
 for a,b in zip(y[te],pred):cm[a,b]+=1
 recall=np.diag(cm)/cm.sum(1);precision=np.divide(np.diag(cm),cm.sum(0),out=np.zeros(len(C)),where=cm.sum(0)>0)
 report={'status':'ordinary_behaviour_baseline_not_threat_detection','dataset_license':'CC BY 4.0 skeleton/keypoint annotations; raw videos are not used in this training run','classes':C,'seed':seed,'split_sizes':[len(x) for x in (tr,va,te)],'best_epoch':be,'validation_balanced_accuracy':best,'test_accuracy':float((pred==y[te]).mean()),'test_balanced_accuracy':float(recall.mean()),'test_recall':dict(zip(C,recall.tolist())),'test_precision':dict(zip(C,precision.tolist())),'confusion_matrix':cm.tolist(),'history':hist,'manifest_sha256':digest(R/'data/dog_behavior/dog_behavior_clips.csv'),'checkpoint_sha256':digest(O/'candidate.safetensors'),'seconds':time.time()-start,'deployment':'not_deployed','feature_dim':85,'input_source':'17-keypoint skeletons only'}
 (O/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('DOG_BEHAVIOR_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
if __name__=='__main__':main()
