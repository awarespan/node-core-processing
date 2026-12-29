"""Build per-class Open Images V6 val sets with verified positives/negatives."""
import csv,json,random,os,shutil
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from scripts.prepare_openimages_weapon import fetch,LICENSE
R=Path('/mnt/awarespan-training-data/datasets/external/open-images-v6-weapon-intake')
BASE=Path('/mnt/awarespan-training-data/datasets/registered/person-dog-open-images-v6-benchmark-v1')
cls=dict(csv.reader((R/'class-descriptions-boxable.csv').open()))
target={k:(0 if v=='Person' else 16) for k,v in cls.items() if v in ('Person','Dog')}
meta={}
with (R/'image-metadata/validation-images-with-rotation.csv').open(newline='') as f:
 for x in csv.DictReader(f):
  if x.get('License')==LICENSE: meta[x['ImageID']]=x
boxes=defaultdict(list)
with (R/'validation-annotations-bbox.csv').open(newline='') as f:
 for x in csv.DictReader(f):
  if x['LabelName'] in target and x['ImageID'] in meta and x['IsGroupOf']!='1' and x['IsDepiction']!='1':
   b=[float(x[k]) for k in ('XMin','YMin','XMax','YMax')]
   if 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1: boxes[x['ImageID']].append((target[x['LabelName']],b))
verified=defaultdict(dict)
with (R/'image-metadata/validation-human-imagelabels.csv').open(newline='') as f:
 for x in csv.DictReader(f):
  if x['Source']=='verification' and x['LabelName'] in target: verified[x['ImageID']][x['LabelName']]=x['Confidence']
names=['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog']
for label,mid,cid in [('person','/m/01g317',0),('dog','/m/0bt9lr',16)]:
 rng=random.Random(20261219+cid); pos=[i for i,v in boxes.items() if any(c==cid for c,b in v)]; neg=[i for i,v in verified.items() if v.get(mid)=='0' and not any(c==cid for c,b in boxes.get(i,[])) and i in meta]
 rng.shuffle(pos); rng.shuffle(neg); sel=pos[:120]+neg[:min(100,len(neg))]
 out=BASE/label
 for d in ('images/val','labels/val'): (out/d).mkdir(parents=True,exist_ok=True)
 jobs=[]
 for i in sel:
  src=BASE/'images/val'/f'{i}.jpg'; dst=out/'images/val'/f'{i}.jpg'
  if dst.exists(): continue
  if src.exists():
   try: os.link(src,dst)
   except OSError: shutil.copy2(src,dst)
  else: jobs.append((i,meta[i],dst))
 failed=[]
 with ThreadPoolExecutor(max_workers=8) as ex:
  for f in as_completed([ex.submit(fetch,x) for x in jobs]):
   i,ok,msg=f.result()
   if not ok: failed.append(i)
 for i in sel:
  if not (out/'images/val'/f'{i}.jpg').exists(): continue
  lines=[f'{c} {(b[0]+b[2])/2:.8f} {(b[1]+b[3])/2:.8f} {b[2]-b[0]:.8f} {b[3]-b[1]:.8f}' for c,b in boxes.get(i,[]) if c==cid]
  (out/'labels/val'/f'{i}.txt').write_text('\n'.join(lines)+('\n' if lines else ''))
 kept=[i for i in sel if (out/'images/val'/f'{i}.jpg').exists()]
 import yaml
 (out/'data.yaml').write_text(yaml.safe_dump({'path':str(out),'train':'images/val','val':'images/val','names':{i:n for i,n in enumerate(names)}},sort_keys=False))
 attr=[{'image_id':i,'license':meta[i]['License'],'author':meta[i].get('Author',''),'title':meta[i].get('Title',''),'landing_url':meta[i].get('OriginalLandingURL',''),'original_url':meta[i].get('OriginalURL','')} for i in kept]
 (out/'attribution.json').write_text(json.dumps(attr,indent=2)+'\n')
 m={'dataset_id':f'open-images-v6-{label}-binary-benchmark','source':'Open Images V6 official validation split','image_license':'CC BY 2.0 per-image','annotation_license':'CC BY 4.0','purpose':'evaluation-only; class-specific human-verified positives and negatives','class_id':cid,'images':len(kept),'positive':sum(any(c==cid for c,b in boxes.get(i,[])) for i in kept),'verified_negative':sum(not any(c==cid for c,b in boxes.get(i,[])) for i in kept),'failed_downloads':len(failed),'test_split_used':False}
 (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n'); print(label,json.dumps(m))
