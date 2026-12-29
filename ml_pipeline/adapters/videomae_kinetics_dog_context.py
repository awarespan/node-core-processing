"""Kinetics-400 dog-action context; research auxiliary, never threat intent."""
import time
from pathlib import Path
import numpy as np
from PIL import Image
from ml_pipeline.adapters.base import ThreatModelAdapter
from ml_pipeline.schema.predictions import StandardDetectionPrediction,StandardModelPrediction
try:
 import torch
 from transformers import VideoMAEImageProcessor,VideoMAEForVideoClassification
except Exception: torch=VideoMAEImageProcessor=VideoMAEForVideoClassification=None
MAP={'grooming dog':'dog.behavior.grooming','sled dog racing':'dog.behavior.running','training dog':'dog.behavior.training','walking the dog':'dog.behavior.walking','petting animal (not cat)':'animal.behavior.human_interaction'}
class VideoMAEKineticsDogContextAdapter(ThreatModelAdapter):
 def __init__(self):
  super().__init__('awarespan-dog-videomae-kinetics-context','1.0.0');self.model=self.processor=None;self.device='cpu';self.threshold=.005
 def load(self,path,config=None):
  if torch is None or VideoMAEForVideoClassification is None:return False
  p=Path(path)
  if not (p/'config.json').is_file() or not ((p/'model.safetensors').is_file() or (p/'pytorch_model.bin').is_file()):return False
  self.device=(config or {}).get('device','cpu');self.threshold=float((config or {}).get('threshold',.005))
  self.processor=VideoMAEImageProcessor.from_pretrained(str(p),local_files_only=True)
  self.model=VideoMAEForVideoClassification.from_pretrained(str(p),local_files_only=True).to(self.device).eval()
  self.artifact_path=str(p);self.is_loaded=True;return True
 def predict(self,frames):
  t=time.perf_counter()
  if not self.health_check():raise RuntimeError('Kinetics adapter not loaded')
  frames=list(frames)
  if len(frames)<2:raise ValueError('Need ordered video frames')
  clip=[]
  for i in np.linspace(0,len(frames)-1,16).round().astype(int):
   a=np.asarray(frames[int(i)])
   if a.ndim!=3 or a.shape[2]<3:raise ValueError('Expected HxWx3 frames')
   clip.append(Image.fromarray(np.ascontiguousarray(a[:,:,:3][:,:,::-1])))
  x=self.processor(images=clip,return_tensors='pt');x={k:v.to(self.device) for k,v in x.items()}
  with torch.inference_mode():probs=torch.softmax(self.model(**x).logits[0].float(),-1).cpu().numpy()
  labels=self.model.config.id2label;out=[]
  for i,c in enumerate(probs):
   raw=str(labels.get(i,labels.get(str(i),''))).lower()
   if raw not in MAP or float(c)<self.threshold:continue
   out.append(StandardDetectionPrediction(class_id=MAP[raw],confidence=float(c),raw_label=raw,metadata={'not_aggression':True,'source_taxonomy':'Kinetics-400'}))
  out.sort(key=lambda p:p.confidence,reverse=True)
  return StandardModelPrediction(model_id=self.model_id,model_version=self.model_version,modality='video',task='action_recognition',taxonomy_version=self.taxonomy_version,predictions=out,inference_latency_ms=(time.perf_counter()-t)*1000,device=self.device,metadata={'research_only':True,'auxiliary_only':True,'not_threat_classifier':True,'license':'CC BY-NC 4.0'})
 def metadata(self):return {'framework':'transformers_videomae','modality':'video','task':'action_recognition','research_only':True,'auxiliary_only':True,'not_threat_classifier':True}
 def health_check(self):return bool(self.is_loaded and self.model is not None and self.processor is not None)
