"""Research-only growl-sound fine-tune with dog-identity-disjoint DogSpeak bark sequences.
Not a dog threat or aggression classifier.
"""
import csv, json, hashlib, time, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from ml_pipeline.training import dog_growl_audio_research as base

VOL=Path('/mnt/awarespan-training-data')
DOGSPEAK=VOL/'datasets/candidates/dogspeak-20261220'
DOG_MANIFEST=DOGSPEAK/'subset_manifest.json'
PREVIOUS=VOL/'runs/awarespan/dog-growl-audio-event-20261220-r1/candidate.pt'
OUT=VOL/'runs/awarespan/dog-growl-dogspeak-ft-20261220-r1'
SEED=20261220

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def report_score(model,x,y):
 model.eval()
 with torch.no_grad(): logits=model(x); pred=logits.argmax(1)
 return base.score(logits,y),pred,torch.softmax(logits,dim=1)[:,1]

def main():
 if OUT.exists(): raise FileExistsError(OUT)
 torch.set_num_threads(2); torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
 dm=json.loads(DOG_MANIFEST.read_text())
 dog_rows=[r for r in dm['records'] if r['split']=='train' and 'error' not in r and r['frames']/r['sample_rate']>=0.20]
 held_rows=[r for r in dm['records'] if r['split']=='heldout_bark_eval' and 'error' not in r and r['frames']/r['sample_rate']>=0.20]
 # Original growl data has train/validation/test splits by dog. Append DogSpeak barkseqs to train only.
 original,groups=base.choose_samples(base.read_events())
 train_original=[r for r in original if r['split']=='train']
 val_original=[r for r in original if r['split']=='val']
 test_original=[r for r in original if r['split']=='test']
 dog_train=[]
 for r in dog_rows:
  d=r['frames']/r['sample_rate']
  dog_train.append({'dog_id':'dogspeak_'+r['dog_id'],'audio':r['path'],'start':0.0,'end':d,'label':'Bark Sequence','target':0,'split':'train','source':'DogSpeak','filename':r['filename']})
 # External barkseq dog identities are never used in fine-tuning or the original growl validation/test.
 dog_held=[]
 for r in held_rows:
  d=r['frames']/r['sample_rate']
  dog_held.append({'dog_id':'dogspeak_'+r['dog_id'],'audio':r['path'],'start':0.0,'end':d,'label':'Bark Sequence','target':0,'split':'heldout_bark_eval','source':'DogSpeak','filename':r['filename']})
 train= train_original + dog_train
 all_features= train + val_original + test_original + dog_held
 print('DATASET_COUNTS',json.dumps({'original_train':len(train_original),'dogspeak_train':len(dog_train),'original_validation':len(val_original),'original_test':len(test_original),'dogspeak_heldout_bark':len(dog_held),'dogspeak_train_dogs':len({x['dog_id'] for x in dog_train}),'dogspeak_heldout_dogs':len({x['dog_id'] for x in dog_held})}),flush=True)
 x,y=base.features_for(all_features)
 ntr=len(train); nval=len(val_original); ntest=len(test_original); nheld=len(dog_held)
 ix_train=torch.arange(0,ntr)
 ix_val=torch.arange(ntr,ntr+nval)
 ix_test=torch.arange(ntr+nval,ntr+nval+ntest)
 ix_held=torch.arange(ntr+nval+ntest,ntr+nval+ntest+nheld)
 model=base.Net()
 ckpt=torch.load(PREVIOUS,map_location='cpu',weights_only=False)
 model.load_state_dict(ckpt['state_dict'])
 initial_val,_,_=report_score(model,x[ix_val],y[ix_val])
 initial_bark_rate=float((report_score(model,x[ix_held],y[ix_held])[1]==1).float().mean())
 # Balanced sampling prevents the larger barkseq set from swamping the smaller growl class.
 counts=np.bincount(y[ix_train].numpy(),minlength=2)
 sample_weights=torch.tensor([1.0/max(counts[int(v)],1) for v in y[ix_train]],dtype=torch.double)
 sampler=WeightedRandomSampler(sample_weights,num_samples=len(ix_train),replacement=True)
 loader=DataLoader(TensorDataset(x[ix_train],y[ix_train]),batch_size=16,sampler=sampler)
 opt=torch.optim.AdamW(model.parameters(),lr=0.00025,weight_decay=0.02)
 best=float(initial_val['balanced_accuracy']); best_epoch=0
 best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
 stall=0; history=[]; start=time.time()
 for ep in range(1,31):
  model.train(); losses=[]
  for xb,yb in loader:
   loss=torch.nn.functional.cross_entropy(model(xb),yb)
   opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(float(loss.detach()))
  val,pred,prob=report_score(model,x[ix_val],y[ix_val])
  bark_rate=float((report_score(model,x[ix_held],y[ix_held])[1]==1).float().mean())
  row={'epoch':ep,'train_loss':float(np.mean(losses)),'validation':val,'heldout_dogspeak_bark_false_positive_rate':bark_rate}
  history.append(row); print('EPOCH',json.dumps(row),flush=True)
  if val['balanced_accuracy']>best+1e-6:
   best=float(val['balanced_accuracy']); best_epoch=ep
   best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stall=0
  else: stall+=1
  if stall>=7: break
 model.load_state_dict(best_state); model.eval()
 with torch.no_grad():
  test_logits=model(x[ix_test]); test=base.score(test_logits,y[ix_test])
  held_logits=model(x[ix_held]); held_pred=held_logits.argmax(1); held_fp=float((held_pred==1).float().mean())
 OUT.mkdir(parents=True,exist_ok=False)
 torch.save({'state_dict':best_state,'labels':['other_dog_call','growl_sound'],'sample_rate':base.SAMPLE_RATE,'clip_seconds':base.CLIP_SECONDS,'n_mels':base.N_MELS,'n_frames':base.N_FRAMES,'semantics':'growl sound event; DogSpeak bark sequences used as weak bark negatives; never threat/intent'},OUT/'candidate.pt')
 metrics={
  'status':'RESEARCH_ONLY_GROWL_SOUND_MODEL_DOGSPEAK_FINETUNE_NOT_THREAT',
  'target':'growl acoustic event vs other dog calls and weak bark-sequence negatives',
  'base_checkpoint_sha256':sha(PREVIOUS),'checkpoint_sha256':sha(OUT/'candidate.pt'),
  'dog_speak_license':'CC BY-NC-SA 4.0; non-commercial research only; attribution and share-alike apply',
  'dog_speak_subset_manifest_sha256':sha(DOG_MANIFEST),'dog_speak_train_dogs':sorted({r['dog_id'] for r in dog_rows}),'dog_speak_heldout_dogs':sorted({r['dog_id'] for r in held_rows}),
  'dog_speak_train_samples':len(dog_train),'dog_speak_heldout_bark_samples':len(dog_held),
  'original_train_samples':len(train_original),'original_validation_samples':len(val_original),'original_test_samples':len(test_original),
  'initial_validation':initial_val,'best_epoch':best_epoch,'best_validation_balanced_accuracy':best,
  'validation_after_selected_checkpoint':base.score(model(x[ix_val]),y[ix_val]),
  'original_test_once_after_selection':test,
  'dogspeak_heldout_bark_false_positive_rate_before':initial_bark_rate,
  'dogspeak_heldout_bark_false_positive_rate_after':held_fp,
  'dog_speak_heldout_label_caveat':'Barkseq metadata labels a bark sequence, not an expert-confirmed absence of growling; held-out rate is a weak external proxy only.',
  'test_policy':'Original dog-play test dog ID 02 retained unchanged and evaluated once after validation-based checkpoint selection.',
  'history':history,'seconds':time.time()-start,'deployment':'NOT_DEPLOYED'}
 (OUT/'report.json').write_text(json.dumps(metrics,indent=2)+'\n')
 print('DOGSPEAK_GROWL_FINETUNE_COMPLETE',json.dumps({k:v for k,v in metrics.items() if k!='history'}),flush=True)
if __name__=='__main__': main()
