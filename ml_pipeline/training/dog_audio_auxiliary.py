"""Research-only dog vocal context/affect models; never treats proxies as aggression."""
import argparse,csv,collections,hashlib,json,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from ai_edge_litert.interpreter import Interpreter
from ml_pipeline.training.fsd50k_research import extract_clip_embedding
V=Path('/mnt/awarespan-training-data')
YAMNET=V/'datasets/awarespan/snapshot-20261218T190302Z/data/weights/yamnet.tflite'
TLS=threading.local()
ACT=['alerting to sounds','begging for food','playing with human','playing with other animals','playing with toy','rest','seeking attention','taking shower']
ENV=['bathroom','indoor (general)','near door','near other animals','near window','on grass','vehicle interior']
ARO=['low','medium','high']; VAL=['negative','neutral','positive']
ENV_MAP={x:x for x in ENV};ENV_MAP['indoor']='indoor (general)'
def readcsv(p):
 with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load_data(task,root):
 train=[];val=[]
 if task=='barkopedia_context':
  for split,dst in [('train',train),('validation',val)]:
   fn='train_label.csv' if split=='train' else 'valid_labels.csv'
   for r in readcsv(root/split/fn):
    act=r['activity'].strip().lower();env=ENV_MAP.get(r['environement'].strip().lower(),None)
    if act not in ACT:raise ValueError('unknown activity '+act)
    p=root/'audio'/split/(r['audio_id']+'.wav')
    if not p.is_file():raise FileNotFoundError(p)
    dst.append({'path':p,'a':ACT.index(act),'b':ENV.index(env) if env else -1})
  return train,val,ACT,ENV,'Barkopedia Dog Activity/Environment','MIT','Activity/environment labels are context proxies, not aggression labels; rare environment values are ignored.'
 if task=='emotionalcanines_affect':
  for breed in ['husky','shiba']:
   for split,dst in [('train',train),('validation',val)]:
    for r in readcsv(root/f'{breed}_{split}_labels.csv'):
     ar=r['arousal'].strip().lower();ve=r['valence'].strip().lower()
     if ar not in ARO or ve not in VAL:raise ValueError('unknown affect label')
     p=root/split/breed/(r['audio_id']+'.wav')
     if not p.is_file():raise FileNotFoundError(p)
     dst.append({'path':p,'a':ARO.index(ar),'b':VAL.index(ve)})
  return train,val,ARO,VAL,'EmotionalCanines Barkopedia dog vocal affect','CC BY-NC-SA 4.0','Dog-disjoint train/validation; arousal and valence are not aggression labels.'
 raise ValueError(task)
def dedupe(train,val):
 seen=collections.defaultdict(list)
 for s,rows in [('train',train),('validation',val)]:
  for i,r in enumerate(rows):seen[hashlib.sha256(r['path'].read_bytes()).hexdigest()].append((s,i))
 bad={h for h,v in seen.items() if len(v)>1}
 return ([r for i,r in enumerate(train) if hashlib.sha256(r['path'].read_bytes()).hexdigest() not in bad],
         [r for i,r in enumerate(val) if hashlib.sha256(r['path'].read_bytes()).hexdigest() not in bad],
         sum(len(v) for h,v in seen.items() if h in bad))
def get_feature(r):
 try:
  if not hasattr(TLS,'it'):
   TLS.it=Interpreter(model_path=str(YAMNET),num_threads=1);TLS.it.allocate_tensors()
  return extract_clip_embedding(r['path'].read_bytes(),TLS.it)
 except Exception:return None
def features(rows,workers):
 out=[];ok=[];bad=0
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,(r,x) in enumerate(zip(rows,pool.map(get_feature,rows)),1):
   if x is None:bad+=1;continue
   ok.append(r);out.append(x)
   if i%500==0:print('FEATURE_PROGRESS',i,'/',len(rows),flush=True)
 return np.asarray(out,np.float32),ok,bad
def metrics(y,pred,classes):
 per={};f1s=[];recalls=[]
 for i,c in enumerate(classes):
  m=y==i;n=int(m.sum())
  if not n:continue
  tp=int(((pred==i)&m).sum());fp=int(((pred==i)&~m).sum());fn=int((m&(pred!=i)).sum())
  pr=tp/max(tp+fp,1);rc=tp/max(tp+fn,1);f=2*pr*rc/max(pr+rc,1e-12)
  per[c]={'support':n,'precision':pr,'recall':rc,'f1':f};f1s.append(f);recalls.append(rc)
 return {'accuracy':float((pred==y).mean()),'macro_f1':float(np.mean(f1s)),'balanced_accuracy':float(np.mean(recalls)),'per_class':per}
def class_weights(y,k):
 z=y[y>=0];cnt=np.bincount(z,minlength=k);w=np.sqrt(len(z)/(k*np.maximum(cnt,1)));w=np.clip(w,.5,4);return torch.tensor(w,dtype=torch.float32)
class Net(nn.Module):
 def __init__(self,n1,n2):
  super().__init__();self.shared=nn.Sequential(nn.Linear(1042,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.3));self.h1=nn.Linear(256,n1);self.h2=nn.Linear(256,n2)
 def forward(self,x):
  z=self.shared(x);return self.h1(z),self.h2(z)
def main():
 p=argparse.ArgumentParser();p.add_argument('--task',choices=['barkopedia_context','emotionalcanines_affect'],required=True)
 p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
 p.add_argument('--workers',type=int,default=6);p.add_argument('--epochs',type=int,default=80);p.add_argument('--patience',type=int,default=8)
 a=p.parse_args()
 if not 1<=a.workers<=12 or not 1<=a.patience<=30: p.error('workers 1..12; patience 1..30')
 if a.run.exists():raise FileExistsError(a.run)
 torch.manual_seed(20261222);np.random.seed(20261222);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 tr,va,c1,c2,source,lic,note=load_data(a.task,a.dataset_root)
 tr,va,dups=dedupe(tr,va);print('DATA_COUNTS',len(tr),len(va),'duplicate_rows_removed',dups,flush=True)
 a.run.mkdir(parents=True)
 xt,tr,err1=features(tr,a.workers);xv,va,err2=features(va,a.workers)
 mean=xt.mean(0);scale=np.maximum(xt.std(0),.01);xt=(xt-mean)/scale;xv=(xv-mean)/scale
 y1=np.array([r['a'] for r in tr],np.int64);y2=np.array([r['b'] for r in tr],np.int64)
 v1=np.array([r['a'] for r in va],np.int64);v2=np.array([r['b'] for r in va],np.int64)
 np.savez_compressed(a.run/'features.npz',x_train=xt,y1_train=y1,y2_train=y2,x_val=xv,y1_val=v1,y2_val=v2)
 train_ds=TensorDataset(torch.from_numpy(xt),torch.from_numpy(y1),torch.from_numpy(y2))
 loader=DataLoader(train_ds,batch_size=128,shuffle=True,num_workers=0)
 net=Net(len(c1),len(c2));opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=1e-4)
 loss1=nn.CrossEntropyLoss(weight=class_weights(y1,len(c1)))
 loss2=nn.CrossEntropyLoss(weight=class_weights(y2,len(c2)),ignore_index=-1)
 best=-1.;best_epoch=0;wait=0;history=[];best_metrics=None
 vx=torch.from_numpy(xv);vy1=torch.from_numpy(v1);vy2=torch.from_numpy(v2)
 for ep in range(1,a.epochs+1):
  net.train();loss_sum=0.;steps=0
  for xb,b1,b2 in loader:
   opt.zero_grad(set_to_none=True);o1,o2=net(xb);loss=loss1(o1,b1)
   if (b2>=0).any():loss=loss+loss2(o2,b2)
   loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.0);opt.step();loss_sum+=float(loss.detach());steps+=1
  net.eval()
  with torch.no_grad():o1,o2=net(vx);p1=o1.argmax(1).numpy();p2=o2.argmax(1).numpy()
  m1=metrics(v1,p1,c1);mask=v2>=0;m2=metrics(v2[mask],p2[mask],c2)
  score=(m1['macro_f1']+m2['macro_f1'])/2
  row={'epoch':ep,'train_loss':loss_sum/max(steps,1),'score':score,'task1':m1,'task2':m2};history.append(row)
  print('EPOCH',ep,'score',round(score,4),'task1_f1',round(m1['macro_f1'],4),'task2_f1',round(m2['macro_f1'],4),flush=True)
  if score>best+0.0005:
   best=score;best_epoch=ep;wait=0;best_metrics={'task1':m1,'task2':m2}
   torch.save({'state_dict':net.state_dict(),'task':a.task,'classes1':c1,'classes2':c2,'selected_epoch':ep,'validation':best_metrics,'feature_extractor':'YAMNet 1042-d mean/max embedding','mean':mean,'scale':scale},a.run/'model.pt')
  else:wait+=1
  if wait>=a.patience:break
 (a.run/'history.json').write_text(json.dumps(history,indent=2)+'\n')
 report={'status':'AUXILIARY_RESEARCH_VALIDATION_ONLY','task':a.task,'source':source,'dataset_root':str(a.dataset_root),'license':lic,
  'train_clips':len(tr),'validation_clips':len(va),'duplicate_rows_removed':dups,'feature_errors_train':err1,'feature_errors_validation':err2,
  'classes1':c1,'classes2':c2,'train_class_counts1':dict(collections.Counter(c1[i] for i in y1)),
  'train_class_counts2':dict(collections.Counter(c2[i] for i in y2 if i>=0)),'ignored_train_task2_labels':int((y2<0).sum()),
  'ignored_validation_task2_labels':int((v2<0).sum()),'selected_epoch':best_epoch,'epochs_completed':len(history),
  'early_stopped':len(history)<a.epochs,'validation_score':best,'validation':best_metrics,
  'test_evaluated':False,'deployment_eligible':False,'deployment':'NOT_DEPLOYED','notes':note,
  'feature_extractor':'YAMNet 1042-dimensional mean/max embedding','model_checkpoint':str(a.run/'model.pt'),
  'model_sha256':hashlib.sha256((a.run/'model.pt').read_bytes()).hexdigest(),'seconds':time.time()-start}
 (a.run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('DOG_AUXILIARY_TRAINING_COMPLETE',json.dumps({'task':a.task,'selected_epoch':best_epoch,'validation_score':best,'validation':best_metrics,'test_evaluated':False}),flush=True)
if __name__=='__main__':
 start=time.time();main()
