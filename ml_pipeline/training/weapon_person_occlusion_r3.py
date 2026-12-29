import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,"/home/ubuntu/awarespan/repo")
from shared.config.settings import get_settings
from ultralytics import YOLO
import torch
v=Path("/mnt/awarespan-training-data");d=v/"datasets/registered/weapon-open-images-v6-ccby20-v1"
b=v/"runs/awarespan/vision-training/weapon_open_images_v6_refine2b_20261221/weights/best.pt"
t=d/"data-person-occlusion-weighted.yaml";o=d/"data-person-occlusion-validation.yaml"
r=v/"runs/awarespan/vision-training/weapon_person_occlusion_r3_20261228"
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for x in iter(lambda:f.read(1<<20),b""):h.update(x)
 return h.hexdigest()
def val(w,y,n):
 z=YOLO(str(w)).val(data=str(y),imgsz=640,batch=8,workers=2,device="cpu",plots=False,verbose=False,project=str(r/"val"),name=n,exist_ok=True)
 return {k:float(x) for k,x in z.results_dict.items()}
if not get_settings().ml_training_enabled:raise RuntimeError("ML guard disabled")
if r.exists() or sha(b)!="4cf378391188d92bf7039563ffe3c3635d016ea49f688fcc7adfd3f7635212d5":raise RuntimeError("run exists or checkpoint hash mismatch")
for p in (t,o,d/"train-person-occlusion-weighted.txt",d/"validation-person-occlusion-only.txt"):
 if not p.is_file():raise FileNotFoundError(p)
if "test" in t.read_text().lower() or "test" in o.read_text().lower():raise RuntimeError("test reference")
r.mkdir(parents=True);torch.set_num_threads(6)
meta={"started":datetime.now(timezone.utc).isoformat(),"base":str(b),"base_sha256":sha(b),"train_entries":8732,"val_images":292,"occlusion_val_images":14,"licenses":"Open Images images CC BY 2.0; annotations CC BY 4.0","test_accessed":False}
(r/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print("BASELINE_FULL",val(b,t,"base_full"),flush=True);print("BASELINE_OCC14",val(b,o,"base_occ14"),flush=True)
YOLO(str(b)).train(data=str(t),project=str(r),name="train",exist_ok=False,epochs=12,patience=5,imgsz=640,batch=8,workers=2,device="cpu",optimizer="AdamW",lr0=.00015,cos_lr=True,close_mosaic=3,seed=42,deterministic=True,amp=False,cache=False,save=True,save_period=3,plots=False,verbose=True)
c=r/"train/weights/best.pt"
if not c.is_file():raise RuntimeError("best checkpoint missing")
q={"candidate":str(c),"sha256":sha(c),"epochs":sum(1 for _ in (r/"train/results.csv").open())-1,"candidate_full":val(c,t,"candidate_full"),"candidate_occ14":val(c,o,"candidate_occ14"),"test_accessed":False,"deployment":"research-only","warning":"14-image occlusion subset is diagnostic only; person overlap is not physical-occlusion ground truth"}
(r/"report.json").write_text(json.dumps(q,indent=2)+"\n");print("VALIDATION_COMPLETE",json.dumps(q),flush=True)
