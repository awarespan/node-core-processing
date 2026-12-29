"""Autonomous follow-on: person-associated occlusion-aware weapon fine-tune.
Waits for the generic 40-epoch base run to finish, then trains and evaluates
only against the original validation split plus a 14-image occlusion subset.
The official test split is never loaded. This is research-only, not deployed.
"""
import csv,json,hashlib,os,time,sys
from pathlib import Path
from datetime import datetime,timezone
import torch
from ultralytics import YOLO

BASE_PID=259057
RUN=Path('/mnt/awarespan-training-data/runs/awarespan/vision-training/weapon_open_images_v6_research_v1_20261219T180838Z')
ROOT=Path('/mnt/awarespan-training-data/datasets/registered/weapon-open-images-v6-ccby20-v1')
BASE_BEST=RUN/'weights/best.pt'
BASE_RESULTS=RUN/'results.csv'
TRAIN_YAML=ROOT/'data-person-occlusion-weighted.yaml'
VAL_YAML=ROOT/'data-person-occlusion-weighted.yaml'
OCC_VAL_YAML=ROOT/'data-person-occlusion-validation.yaml'
OUTROOT=Path('/mnt/awarespan-training-data/runs/awarespan/vision-training')
LOG=Path('/mnt/awarespan-training-data/artifacts/experiments/weapon-person-occlusion-finetune-20261220.log')
WAIT_LIMIT=12*60*60

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def log(msg):
 print(datetime.now(timezone.utc).isoformat(),msg,flush=True)

def base_still_running():
 p=Path(f'/proc/{BASE_PID}/cmdline')
 try: cmd=p.read_bytes().replace(b'\0',b' ').decode()
 except FileNotFoundError:return False
 return 'train_from_manifest.py' in cmd and 'weapon_open_images_v6_research_v1' in cmd

def metric_dict(result):
 d=getattr(result,'results_dict',{})
 return {str(k):float(v) for k,v in d.items() if isinstance(v,(int,float))}

def wait_for_base():
 start=time.time(); last=0
 while base_still_running():
  if time.time()-start>WAIT_LIMIT: raise TimeoutError('Generic weapon training exceeded 12h; occlusion fine-tune not launched.')
  if time.time()-last>600:
   log('WAITING_FOR_GENERIC_BASE '+str(round(time.time()-start))+' seconds')
   last=time.time()
  time.sleep(45)
 if not BASE_BEST.is_file() or not BASE_RESULTS.is_file():
  raise RuntimeError('Generic base checkpoint/results missing; cannot start fine-tune.')
 with BASE_RESULTS.open(newline='') as f:
  reader=csv.DictReader(f)
  reader.fieldnames=[name.strip() for name in (reader.fieldnames or [])]
  rows=[{k.strip(): (v.strip() if isinstance(v,str) else v) for k,v in row.items()} for row in reader]
 if len(rows)!=40 or int(float(rows[-1]['epoch']))!=40:
  raise RuntimeError(f'Generic base did not complete 40 epochs (results rows={len(rows)}); fine-tune aborted.')
 return rows

def main():
 torch.set_num_threads(2)
 for p in (TRAIN_YAML,VAL_YAML,OCC_VAL_YAML):
  if not p.is_file(): raise FileNotFoundError(p)
 log('WATCHER_STARTED; official test data excluded')
 base_rows=wait_for_base()
 base_hash=sha(BASE_BEST)
 log('GENERIC_BASE_COMPLETE rows=40 sha256='+base_hash)
 tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 name='weapon_person_occlusion_ft_v1_'+tag
 # Baseline metrics on the ordinary validation split and small occlusion-only subset.
 base=YOLO(str(BASE_BEST))
 baseline_val=metric_dict(base.val(data=str(VAL_YAML),imgsz=640,batch=8,workers=2,device='cpu',plots=False,verbose=True))
 baseline_occ=metric_dict(base.val(data=str(OCC_VAL_YAML),imgsz=640,batch=8,workers=2,device='cpu',plots=False,verbose=True))
 log('BASELINE_VAL '+json.dumps(baseline_val))
 log('BASELINE_OCCLUSION_VAL '+json.dumps(baseline_occ))
 model=YOLO(str(BASE_BEST))
 result=model.train(data=str(TRAIN_YAML),epochs=15,imgsz=640,batch=8,workers=2,device='cpu',
  project=str(OUTROOT),name=name,exist_ok=False,plots=False,verbose=True,
  patience=6,lr0=0.0005,cos_lr=True,close_mosaic=3,mosaic=0.5,mixup=0.0)
 run=OUTROOT/name;best=run/'weights/best.pt'
 if not best.is_file(): raise RuntimeError('Occlusion fine-tune completed without best.pt')
 tuned=YOLO(str(best))
 tuned_val=metric_dict(tuned.val(data=str(VAL_YAML),imgsz=640,batch=8,workers=2,device='cpu',plots=False,verbose=True))
 tuned_occ=metric_dict(tuned.val(data=str(OCC_VAL_YAML),imgsz=640,batch=8,workers=2,device='cpu',plots=False,verbose=True))
 report={'status':'RESEARCH_ONLY_STAGED_NOT_DEPLOYED','run_id':name,'base_checkpoint':str(BASE_BEST),'base_checkpoint_sha256':base_hash,
  'fine_tuned_checkpoint':str(best),'fine_tuned_checkpoint_sha256':sha(best),'epochs_requested':15,
  'train_list':str(ROOT/'train-person-occlusion-weighted.txt'),'train_entries':8732,'original_unique_train_images':7380,
  'person_occlusion_candidate_train_images':676,'repeat_factor':3,'validation_images':292,
  'person_occlusion_candidate_validation_images':14,'baseline_validation':baseline_val,'baseline_occlusion_validation':baseline_occ,
  'fine_tuned_validation':tuned_val,'fine_tuned_occlusion_validation':tuned_occ,
  'official_test_accessed':False,'license':'Open Images images CC BY 2.0; source annotations CC BY 4.0',
  'occlusion_definition':'original IsOccluded=1 plus intersection/weapon-box-area >=0.15 with annotated Person bbox; candidate association only, not guaranteed physical occluder',
  'deployment':'NOT_DEPLOYED'}
 (run/'awarespan_occlusion_finetune_report.json').write_text(json.dumps(report,indent=2)+'\n')
 log('OCCLUSION_FINETUNE_COMPLETE '+json.dumps(report))
if __name__=='__main__':
 try:main()
 except Exception as e:
  log('OCCLUSION_FINETUNE_ABORTED '+repr(e))
  raise
