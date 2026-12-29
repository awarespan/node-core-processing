import json,hashlib,time,random
from pathlib import Path
from collections import Counter
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from PIL import Image
from transformers import VideoMAEImageProcessor,VideoMAEForVideoClassification
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ml_pipeline.training.train_tigdog_action_research import records,split,CL
BASE=Path('/mnt/awarespan-training-data/models/pretrained/dog/videomae-small-kinetics-safe')
OUT=Path('/mnt/awarespan-training-data/runs/awarespan/dog-action-videomae-kinetics-20261220-r1')
CACHE=Path('/mnt/awarespan-training-data/artifacts/experiments/tigdog_videomae_features_20261220.npz')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Head(nn.Module):
 def __init__(self,d,n):
  super().__init__();self.net=nn.Sequential(nn.LayerNorm(d),nn.Dropout(.3),nn.Linear(d,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,n))
 def forward(self,x):return self.net(x)
def main():
 if OUT.exists():raise FileExistsError(OUT)
 torch.set_num_threads(4);random.seed(17);np.random.seed(17);torch.manual_seed(17)
 rs=records();tr,va,te,seed=split(rs);print('RECORDS',len(rs),dict(Counter(r['label'] for r in rs)),'SPLIT',seed,flush=True)
 proc=VideoMAEImageProcessor.from_pretrained(str(BASE),local_files_only=True)
 model=VideoMAEForVideoClassification.from_pretrained(str(BASE),local_files_only=True).eval()
 for p in model.parameters():p.requires_grad=False
 dim=model.config.hidden_size;print('ENCODER_DIM',dim,flush=True)
 if CACHE.exists():
  z=np.load(CACHE);X=z['X'];sid=z['sid'];labs=z['labels']
  assert len(X)==len(rs) and list(labs)==[r['label'] for r in rs]
 else:
  feats=[];sid=[];labs=[]
  for n,r in enumerate(rs):
   imgs=[]
   for path in r['paths']:
    with Image.open(path) as im:imgs.append(im.convert('RGB'))
   x=proc(images=imgs,return_tensors='pt')
   with torch.inference_mode():f=model.videomae(**x).last_hidden_state.mean(1)[0].cpu().numpy()
   feats.append(f);sid.append(r['sid']);labs.append(r['label'])
   if (n+1)%16==0:print('FEATURES',n+1,'/',len(rs),flush=True)
  X=np.asarray(feats,np.float32);sid=np.asarray(sid);labs=np.asarray(labs)
  np.savez_compressed(CACHE,X=X,sid=sid,labels=labs);print('FEATURE_CACHE_SAVED',X.shape,flush=True)
 y=np.asarray([CL.index(str(v)) for v in labs]);groups=np.asarray(sid)
 ix=lambda part:np.asarray([i for i,g in enumerate(groups) if int(g) in part],int)
 it,iv,ie=ix(tr),ix(va),ix(te)
 assert not(set(groups[it])&set(groups[iv]) or set(groups[it])&set(groups[ie]) or set(groups[iv])&set(groups[ie]))
 X=torch.tensor(X);Y=torch.tensor(y).long()
 weights=torch.tensor(len(it)/(len(CL)*np.bincount(y[it],minlength=len(CL))),dtype=torch.float32)
 h=Head(dim,len(CL));opt=torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.02)
 dl=DataLoader(TensorDataset(X[it],Y[it]),batch_size=16,shuffle=True)
 best=-1;state=None;be=0;wait=0;hist=[];start=time.time()
 for ep in range(1,101):
  h.train();losses=[]
  for xx,yy in dl:
   loss=nn.functional.cross_entropy(h(xx),yy,weight=weights,label_smoothing=.03)
   opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
  h.eval()
  with torch.no_grad():pred=h(X[iv]).argmax(1).numpy()
  rec=[float((pred[y[iv]==c]==c).mean()) if np.any(y[iv]==c) else 0 for c in range(len(CL))]
  ba=float(np.mean(rec));row={'epoch':ep,'loss':float(np.mean(losses)),'val_balanced_accuracy':ba};hist.append(row);print('EPOCH',json.dumps(row),flush=True)
  if ba>best+1e-6:best=ba;be=ep;state={k:v.cpu().clone() for k,v in h.state_dict().items()};wait=0
  else:wait+=1
  if wait>=12:break
 h.load_state_dict(state);h.eval()
 with torch.no_grad():pred=h(X[ie]).argmax(1).numpy()
 cm=np.zeros((len(CL),len(CL)),int)
 for a,b in zip(y[ie],pred):cm[a,b]+=1
 rec=np.diag(cm)/np.maximum(cm.sum(1),1);prec=np.diag(cm)/np.maximum(cm.sum(0),1)
 OUT.mkdir(parents=True);from safetensors.torch import save_file
 save_file({k:v.contiguous() for k,v in state.items()},str(OUT/'candidate_head.safetensors'))
 (OUT/'model_metadata.json').write_text(json.dumps({'classes':CL,'feature_dim':dim,'base_model':'MCG-NJU/videomae-small-finetuned-kinetics','base_sha256':sha(BASE/'model.safetensors')},indent=2)+'\n')
 report={'status':'ordinary_dog_action_research_not_threat_detection','source':'TigDog v1.0; shot-disjoint 100-shot split','license':'TigDog non-commercial research only; VideoMAE base CC BY-NC 4.0','classes':CL,'intervals':len(rs),'split_sizes':{'train':len(it),'validation':len(iv),'test':len(ie)},'best_epoch':be,'validation_balanced_accuracy':best,'test_accuracy':float((pred==y[ie]).mean()),'test_balanced_accuracy':float(rec.mean()),'test_recall':dict(zip(CL,rec.tolist())),'test_precision':dict(zip(CL,prec.tolist())),'confusion_matrix':cm.tolist(),'base_model_sha256':sha(BASE/'pytorch_model.bin'),'checkpoint_sha256':sha(OUT/'candidate_head.safetensors'),'feature_cache_sha256':sha(CACHE),'history':hist,'seconds':time.time()-start,'deployment':'NOT_DEPLOYED'}
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('VIDEOMAE_TIGDOG_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
if __name__=='__main__':main()
