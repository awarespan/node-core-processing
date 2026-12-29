"""Build a small Open Images V6 validation-only person/dog benchmark."""
import csv,json,random
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from scripts.prepare_openimages_weapon import fetch,LICENSE
R=Path('/mnt/awarespan-training-data/datasets/external/open-images-v6-weapon-intake')
O=Path('/mnt/awarespan-training-data/datasets/registered/person-dog-open-images-v6-benchmark-v1')
classes=dict(csv.reader((R/'class-descriptions-boxable.csv').open()))
target={k:(0 if v=='Person' else 16) for k,v in classes.items() if v in ('Person','Dog')}
meta={}
with (R/'image-metadata/validation-images-with-rotation.csv').open(newline='') as f:
 for x in csv.DictReader(f):
  if x.get('License')==LICENSE: meta[x['ImageID']]=x
boxes=defaultdict(list)
with (R/'validation-annotations-bbox.csv').open(newline='') as f:
 for x in csv.DictReader(f):
  if x['LabelName'] not in target or x['ImageID'] not in meta or x['IsGroupOf']=='1' or x['IsDepiction']=='1': continue
  b=[float(x[k]) for k in ('XMin','YMin','XMax','YMax')]
  if 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1: boxes[x['ImageID']].append((target[x['LabelName']],b))
verified=defaultdict(dict)
with (R/'image-metadata/validation-human-imagelabels.csv').open(newline='') as f:
 for x in csv.DictReader(f):
  if x['Source']=='verification' and x['LabelName'] in target: verified[x['ImageID']][x['LabelName']]=x['Confidence']
rng=random.Random(20261219); pos={c:[i for i,v in boxes.items() if any(z[0]==c for z in v)] for c in (0,16)}
for v in pos.values(): rng.shuffle(v)
sel=set(pos[0][:100])|set(pos[16][:100])
neg=[i for i,v in verified.items() if v.get('/m/01g317')=='0' and v.get('/m/0bt9lr')=='0' and i in meta and i not in boxes]
rng.shuffle(neg); sel.update(neg[:100]); sel=[i for i in sel if i in meta]
if len(sel)<100: raise RuntimeError('Insufficient licensed validation images')
for d in ('images/val','labels/val'): (O/d).mkdir(parents=True,exist_ok=True)
for i in sel:
 lines=[f'{c} {(b[0]+b[2])/2:.8f} {(b[1]+b[3])/2:.8f} {b[2]-b[0]:.8f} {b[3]-b[1]:.8f}' for c,b in boxes.get(i,[])]
 (O/'labels/val'/f'{i}.txt').write_text('\n'.join(lines)+('\n' if lines else ''))
failed=[]
with ThreadPoolExecutor(max_workers=12) as ex:
 for f in as_completed([ex.submit(fetch,(i,meta[i],O/'images/val'/f'{i}.jpg')) for i in sel]):
  i,ok,msg=f.result()
  if not ok: failed.append(i)
for i in failed: (O/'labels/val'/f'{i}.txt').unlink(missing_ok=True)
kept=[i for i in sel if (O/'images/val'/f'{i}.jpg').is_file()]
names=['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog']
import yaml
(O/'data.yaml').write_text(yaml.safe_dump({'path':str(O),'val':'images/val','names':{i:n for i,n in enumerate(names)}},sort_keys=False))
attr=[{'image_id':i,'license':meta[i]['License'],'author':meta[i].get('Author',''),'title':meta[i].get('Title',''),'landing_url':meta[i].get('OriginalLandingURL',''),'original_url':meta[i].get('OriginalURL','')} for i in kept]
(O/'attribution.json').write_text(json.dumps(attr,indent=2)+'\n')
counts={'images':len(kept),'person_positive':sum(any(c==0 for c,b in boxes.get(i,[])) for i in kept),'dog_positive':sum(any(c==16 for c,b in boxes.get(i,[])) for i in kept),'verified_negative_both':sum(i not in boxes for i in kept),'failed_downloads':len(failed)}
m={'dataset_id':'person-dog-open-images-v6-benchmark-v1','source':'Open Images V6 official validation split','image_license':'CC BY 2.0 per-image','annotation_license':'CC BY 4.0','purpose':'evaluation-only; not a training set','counts':counts,'test_split_used':False,'status':'ACQUIRED_REQUIRES_QA'}
(O/'manifest.json').write_text(json.dumps(m,indent=2)+'\n'); print(json.dumps(m,indent=2))
