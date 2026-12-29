"""One-shot, licence-filtered evaluation of the selected FSD50K checkpoint."""
import argparse,collections,hashlib,json,re,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,torch
from ai_edge_litert.interpreter import Interpreter
from ml_pipeline.training.fsd50k_research import extract_clip_embedding
V=Path('/mnt/awarespan-training-data')
DATA=V/'datasets/awarespan/snapshot-20261218T190302Z/data'
TEST=V/'datasets/external/fsd50k-hf-eval-complete-20261222/data'
CKPT=V/'runs/awarespan/fsd50k-pilot-20epoch-20261222/epochs/epoch-0005/checkpoint.pt'
TLS=threading.local()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def allowed(s):return bool(re.fullmatch(r'https?://creativecommons.org/(licenses/by/|publicdomain/zero/)[0-9.]+/?',s or ''))
def ap_score(s,y):
 o=np.argsort(-s,axis=0);t=np.take_along_axis(y,o,axis=0)
 p=np.cumsum(t,axis=0)/np.arange(1,len(t)+1,dtype=np.float32)[:,None]
 ap=(p*t).sum(0)/np.maximum(t.sum(0),1)
 return ap,(y.sum(0)>0)&(y.sum(0)<len(y))
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);p.add_argument('--run',type=Path,default=V/'runs/awarespan/fsd50k-full-test-eval-20261222');a=p.parse_args()
 if not 1<=a.workers<=16:p.error('workers must be 1..16')
 if a.run.exists():raise FileExistsError(a.run)
 torch.set_num_threads(6);torch.set_num_interop_threads(1)
 ck=torch.load(CKPT,map_location='cpu',weights_only=False);labels=ck['config']['labels'];li={x:i for i,x in enumerate(labels)}
 dev=V/'datasets/awarespan/snapshot-20261218T190302Z/data/raw/fsd50k-mirror'
 elig=json.loads((V/'runs/awarespan/fsd50k-pilot-20epoch-20261222/eligible_clips.json').read_text())
 info=json.loads((dev/'metadata/dev_clips_info_FSD50K.json').read_text())
 train_up={info[x['fname']]['uploader'] for x in elig}
 shards=sorted(TEST.glob('test-*.parquet'))
 if len(shards)!=5:raise RuntimeError(f'expected 5 test shards, got {len(shards)}')
 def feat(item):
  fid,audio=item
  if not hasattr(TLS,'it'):
   TLS.it=Interpreter(model_path=str(DATA/'weights/yamnet.tflite'),num_threads=1);TLS.it.allocate_tensors()
  return fid,extract_clip_embedding(audio,TLS.it),hashlib.sha256(audio).hexdigest()
 X=[];Y=[];H=[];IDS=[];lic=collections.Counter();skip=collections.Counter();test_up=set();scanned=0
 start=time.time()
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for sh in shards:
   pf=pq.ParquetFile(sh);before=len(X)
   for batch in pf.iter_batches(batch_size=64,columns=['freesound_id','labels','license','uploader','source_partition','audio']):
    jobs=[];ys=[]
    for r in batch.to_pylist():
     scanned+=1;lic[r.get('license') or 'unknown']+=1;test_up.add(r.get('uploader'))
     if r.get('source_partition')!='eval':skip['not_eval']+=1;continue
     if not allowed(r.get('license')):skip['license']+=1;continue
     if r.get('uploader') in train_up:skip['uploader_overlap']+=1;continue
     audio=(r.get('audio') or {}).get('bytes')
     if not audio:skip['missing_audio']+=1;continue
     y=np.zeros(len(labels),np.float32)
     for lab in (r.get('labels') or []):
      if lab in li:y[li[lab]]=1
     jobs.append((str(r['freesound_id']),audio));ys.append(y)
    for (fid,x,h),y in zip(pool.map(feat,jobs),ys):IDS.append(fid);X.append(x);H.append(h);Y.append(y)
   print(json.dumps({'shard':sh.name,'scanned':scanned,'features':len(X),'added':len(X)-before}),flush=True)
 if scanned!=10231:raise RuntimeError(f'expected 10231 eval rows, got {scanned}')
 dup=collections.defaultdict(list)
 for i,h in enumerate(H):dup[h].append(i)
 dup_groups={h:ix for h,ix in dup.items() if len(ix)>1}
 keep=[i for i,h in enumerate(H) if len(dup[h])==1]
 x=np.stack([X[i] for i in keep]).astype(np.float32);y=np.stack([Y[i] for i in keep]).astype(np.float32)
 ids=[IDS[i] for i in keep]
 if len(x)<1000:raise RuntimeError('too few eligible test clips')
 mean=ck['mean'].cpu().numpy();scale=ck['scale'].cpu().numpy()
 x=np.clip((x-mean)/np.maximum(scale,.01),-10,10)
 net=torch.nn.Sequential(torch.nn.Linear(1042,256),torch.nn.LayerNorm(256),torch.nn.ReLU(),torch.nn.Dropout(.25),torch.nn.Linear(256,200))
 net.load_state_dict(ck['model']);net.eval()
 with torch.no_grad():probs=torch.sigmoid(net(torch.from_numpy(x))).numpy()
 ap,sup=ap_score(probs,y);pred=probs>=.5;per={}
 for i,lab in enumerate(labels):
  if not sup[i]:continue
  tp=int(((pred[:,i])&(y[:,i]>0)).sum());fp=int(((pred[:,i])&(y[:,i]==0)).sum());fn=int(((~pred[:,i])&(y[:,i]>0)).sum())
  pr=tp/max(tp+fp,1);rc=tp/max(tp+fn,1)
  per[lab]={'ap':float(ap[i]),'precision_05':pr,'recall_05':rc,'f1_05':2*pr*rc/max(pr+rc,1e-12),'support':int(y[:,i].sum())}
 priority={t:{k:v for k,v in per.items() if t in k.lower()} for t in ['dog','bark','growl','gunshot','scream','shout','human_voice','cry','glass_break','siren','alarm']}
 priority={k:v for k,v in priority.items() if v}
 a.run.mkdir(parents=True,exist_ok=False)
 np.savez_compressed(a.run/'test_predictions.npz',ids=np.array(ids),probabilities=probs,targets=y,labels=np.array(labels))
 report={'status':'FULL_FSD50K_EVAL_COMPLETE_RESEARCH_ONLY','source':'FSD50K eval split mirrored from quinnlue/FSD50K-16k','source_doi':'10.5281/zenodo.4060432','checkpoint':str(CKPT),'checkpoint_sha256':sha(CKPT),'selected_epoch':int(ck['epoch']),'data_shards':[{'name':s.name,'sha256':sha(s),'bytes':s.stat().st_size} for s in shards],'source_rows':scanned,'eligible_before_duplicate_filter':len(X),'evaluated_clips':len(keep),'excluded':dict(skip),'license_counts':dict(lic),'license_filter':'CC BY and CC0 only; non-commercial-only and Sampling+ clips excluded','train_uploader_count':len(train_up),'test_uploader_count':len(test_up),'uploader_overlap':len(train_up & test_up),'duplicate_audio_groups':len(dup_groups),'duplicate_rows_removed':len(X)-len(keep),'macro_average_precision':float(ap[sup].mean()),'supported_labels':int(sup.sum()),'per_label':per,'priority_classes':priority,'validation_macro_ap':json.loads((V/'runs/awarespan/fsd50k-pilot-20epoch-20261222/selected.json').read_text())['validation']['macro_average_precision'],'test_evaluated':True,'deployment':'NOT_DEPLOYED','seconds':time.time()-start}
 (a.run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('FSD50K_FULL_TEST_EVALUATION_COMPLETE',json.dumps({k:report[k] for k in ['evaluated_clips','excluded','duplicate_audio_groups','macro_average_precision','supported_labels','priority_classes','seconds']}),flush=True)
if __name__=='__main__':main()
