"""AudioSet AST dog-vocalization context head; auxiliary only, never threat intent."""
import time,os
from pathlib import Path
from typing import Any
import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
from ml_pipeline.adapters.base import ThreatModelAdapter
from ml_pipeline.schema.predictions import StandardDetectionPrediction,StandardModelPrediction
try:
 import torch
 from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
except Exception: torch=AutoFeatureExtractor=AutoModelForAudioClassification=None
DOG_LABELS={'Bark':'audio.context.dog_bark','Growling':'audio.context.dog_growl','Howl':'audio.context.dog_howl','Whimper (dog)':'audio.context.dog_whimper','Whimper':'audio.context.animal_whimper','Canidae, dogs, wolves':'audio.context.canid_sound','Dog':'audio.context.dog_sound'}
class ASTDogAudioContextAdapter(ThreatModelAdapter):
 def __init__(self):
  super().__init__('awarespan-dog-ast-audioset-context','1.0.0');self.model=self.processor=None;self.device='cpu';self.sample_rate=16000
 def load(self,path,config=None):
  p=Path(path)
  if torch is None or not (p/'model.safetensors').is_file():return False
  self.device=(config or {}).get('device','cpu');self.sample_rate=int((config or {}).get('sample_rate',16000))
  self.processor=AutoFeatureExtractor.from_pretrained(str(p),local_files_only=True)
  self.model=AutoModelForAudioClassification.from_pretrained(str(p),local_files_only=True).to(self.device).eval()
  self.labels={int(k):v for k,v in self.model.config.id2label.items()};self.is_loaded=True;self.artifact_path=str(p);return True
 def _samples(self,x):
  sr=self.sample_rate
  if isinstance(x,str) and os.path.isfile(x):
   sr,a=wavfile.read(x)
  elif isinstance(x,tuple) and len(x)==2:a,sr=x
  elif isinstance(x,np.ndarray):a=x
  else:return np.zeros(0,np.float32),sr
  a=np.asarray(a)
  if a.ndim>1:a=a.mean(axis=1)
  if np.issubdtype(a.dtype,np.integer):a=a.astype(np.float32)/float(max(abs(np.iinfo(a.dtype).min),np.iinfo(a.dtype).max))
  else:a=a.astype(np.float32)
  if len(a) and np.max(np.abs(a))>1:a=a/np.max(np.abs(a))
  if int(sr)!=self.sample_rate:
   from math import gcd
   g=gcd(int(sr),self.sample_rate);a=resample_poly(a,self.sample_rate//g,int(sr)//g).astype(np.float32);sr=self.sample_rate
  return a,int(sr)
 def predict(self,input_data:Any):
  t=time.perf_counter()
  if not self.health_check():raise RuntimeError('AST adapter not loaded')
  a,sr=self._samples(input_data);scores={}
  for st in range(0,max(1,len(a)),5*sr):
   w=a[st:st+10*sr]
   if len(w)<int(.25*sr):continue
   x=self.processor(w,sampling_rate=sr,return_tensors='pt')
   x={k:v.to(self.device) for k,v in x.items()}
   with torch.inference_mode():pr=torch.softmax(self.model(**x).logits[0].float(),-1).cpu().numpy()
   for i,c in enumerate(pr):
    label=self.labels.get(i,'')
    if label in DOG_LABELS:scores[label]=max(scores.get(label,0.),float(c))
  out=[StandardDetectionPrediction(class_id=DOG_LABELS[k],confidence=v,raw_label=k,duration_ms=round(len(a)/sr*1000,1),metadata={'not_threat':True,'source_taxonomy':'AudioSet'}) for k,v in scores.items() if v>=.005]
  out.sort(key=lambda z:z.confidence,reverse=True)
  return StandardModelPrediction(model_id=self.model_id,model_version=self.model_version,modality='acoustic',task='audio_event_classification',taxonomy_version=self.taxonomy_version,predictions=out,inference_latency_ms=(time.perf_counter()-t)*1000,device=self.device,metadata={'research_only':True,'auxiliary_only':True,'not_threat_classifier':True,'license':'BSD-3-Clause','sample_rate':sr,'duration_s':round(len(a)/sr,2)})
 def metadata(self):return {'framework':'transformers_ast','modality':'acoustic','task':'audio_event_classification','research_only':True,'auxiliary_only':True,'not_threat_classifier':True}
 def health_check(self):return bool(self.is_loaded and self.model is not None and self.processor is not None)
