"""AirTLab training/validation-only research refit; never accesses test media."""
import csv,json,hashlib,time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from ml_pipeline.training.temporal_features import prepare,load_cached_feature
from ml_pipeline.training.temporal_pilot import build_model

BASE=Path('/mnt/awarespan-training-data/datasets')
INDEX=BASE/'awarespan/manifests/airtlab-physical-aggression-proxy-v1.csv'
ROOT=BASE
WEIGHTS=BASE/'awarespan/snapshot-20261218T190302Z/data/weights/mobilenet_v3_small-047dcff4.pth'
CACHE=Path('/mnt/awarespan-training-data/processed/airtlab-trainval-features-8f-128px')
OUT=Path('/mnt/awarespan-training-data/runs/awarespan/human-airtlab-trainval-only-8f128-20261220-r2')
WH='047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
LABELS=['ordinary_activity','violent_action']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def evaluate(model,x,y,rows):
 model.eval()
 with torch.no_grad(): logits=model.classify_features(x)
 pred=logits.argmax(1); mat=[[int(((y==i)&(pred==j)).sum()) for j in range(2)] for i in range(2)]
 tn,fp=mat[0];fn,tp=mat[1]
 clip={'n':len(y),'accuracy':float((pred==y).float().mean()),'balanced_accuracy':(tn/(tn+fp)+tp/(tp+fn))/2,'confusion_matrix':mat}
 buckets={}
 for i,r in enumerate(rows): buckets.setdefault(r['group_id'],[]).append(i)
 gy=[];gl=[]
 for ix in buckets.values():
  if len({int(y[i]) for i in ix})!=1: raise ValueError('inconsistent group labels')
  gy.append(y[ix[0]]);gl.append(logits[ix].mean(0))
 gy=torch.stack(gy);gp=torch.stack(gl).argmax(1)
 gm=[[int(((gy==i)&(gp==j)).sum()) for j in range(2)] for i in range(2)]
 tn,fp=gm[0];fn,tp=gm[1]
 return {'clip':clip,'group':{'n':len(gy),'accuracy':float((gp==gy).float().mean()),'balanced_accuracy':(tn/(tn+fp)+tp/(tp+fn))/2,'confusion_matrix':gm},'loss':float(nn.functional.cross_entropy(logits,y))}

def main():
 if OUT.exists(): raise FileExistsError(OUT)
 torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
 auth=json.loads(Path('/home/ubuntu/awarespan/repo/datasets/manifests/airtlab_physical_aggression_proxy.json').read_text())
 if not auth.get('training_authorized') or auth.get('authorized_by')!='owner' or auth.get('commercial_use_authorized') is not False:
  raise RuntimeError('owner research authorization absent')
 if sha(WEIGHTS)!=WH: raise RuntimeError('encoder checksum mismatch')
 allrows=list(csv.DictReader(INDEX.open()))
 rows=[r for r in allrows if r['split'] in ('train','val')]
 if len(rows)!=314: raise ValueError('expected 314 train/val rows')
 tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
 if (len(tr),len(va))!=(274,40): raise ValueError('split count mismatch')
 if set(r['group_id'] for r in tr)&set(r['group_id'] for r in va): raise ValueError('group leakage')
 # Verify only train/validation file paths and checksums. Test paths are never opened.
 for r in rows:
  p=(ROOT/r['path']).resolve()
  if ROOT.resolve() not in p.parents or not p.is_file() or sha(p)!=r['sha256']: raise ValueError('train/val media integrity failure')
  if r['source_id']!='airtlab_2020' or r['rights']!='research_education': raise ValueError('unexpected source/rights')
 while True:
  st=prepare(ROOT,rows,WEIGHTS,WH,CACHE,8,128,8);print('FEATURE_CACHE',json.dumps(st),flush=True)
  if st['remaining']==0: break
 xs={s:torch.stack([load_cached_feature(CACHE,r,WH,8,128) for r in rr]) for s,rr in [('train',tr),('val',va)]}
 ys={s:torch.tensor([LABELS.index(r['label']) for r in rr]) for s,rr in [('train',tr),('val',va)]}
 model=build_model(frames=8,weights_path=WEIGHTS)
 counts=torch.bincount(ys['train'],minlength=2).float();weights=counts.sum()/(2*counts)
 opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,weight_decay=.01)
 loader=DataLoader(TensorDataset(xs['train'],ys['train']),batch_size=16,shuffle=True)
 best=-1;state=None;best_epoch=0;stall=0;history=[];start=time.time()
 for ep in range(1,31):
  model.train();losses=[]
  for xb,yb in loader:
   loss=nn.functional.cross_entropy(model.classify_features(xb),yb,weight=weights,label_smoothing=.04)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1);opt.step();losses.append(float(loss.detach()))
  m=evaluate(model,xs['val'],ys['val'],va);history.append({'epoch':ep,'train_loss':float(np.mean(losses)),'validation':m});print('EPOCH',json.dumps(history[-1]),flush=True)
  score=m['group']['balanced_accuracy']
  if score>best+1e-6:best=score;best_epoch=ep;state={k:v.cpu().clone() for k,v in model.state_dict().items()};stall=0
  else:stall+=1
  if stall>=8:break
 OUT.mkdir(parents=True);torch.save({'state_dict':state,'labels':LABELS,'frames':8,'size':128},OUT/'candidate.pt')
 report={'status':'research_only_trainval_candidate','source':'AirTLab physical aggression proxy','train_clips':274,'validation_clips':40,'frames':8,'size':128,'test_media_opened':False,'test_clips_evaluated':0,'best_epoch':best_epoch,'best_validation_group_balanced_accuracy':best,'history':history,'encoder_sha256':WH,'index_sha256':sha(INDEX),'candidate_sha256':sha(OUT/'candidate.pt'),'seconds':time.time()-start,'participant_independent':False,'commercial_use_authorized':False,'deployment':'not_deployed'}
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('HUMAN_TRAINVAL_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
if __name__=='__main__':main()
