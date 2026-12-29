"""FSD50K weak-label adapter for the shared AWARESPAN audio encoder."""
from __future__ import annotations
import csv, io, json
from collections import OrderedDict, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import Dataset
from ml_pipeline.training.unified_av_data import AVTrainingSample, WindowTime
from ml_pipeline.training.unified_av_audio_sources import MEL_BANK, SR, FRAMES


def _allowed_license(url: str) -> bool:
    value=(url or "").lower().rstrip("/")
    return ("/licenses/by/" in value or "/licenses/by-nc/" in value
            or "/publicdomain/zero/" in value)


def _full_clip_logmel(encoded: bytes) -> torch.Tensor:
    audio,rate=sf.read(io.BytesIO(encoded),dtype="float32",always_2d=True)
    if audio.size==0 or not np.isfinite(audio).all() or not 8000<=rate<=192000:
        raise ValueError("invalid FSD50K audio payload")
    audio=audio.mean(axis=1)
    if rate!=SR:
        from scipy.signal import resample_poly
        audio=resample_poly(audio,SR,rate).astype(np.float32)
    max_len=12*SR
    if len(audio)>max_len:
        start=(len(audio)-max_len)//2;audio=audio[start:start+max_len]
    from scipy.signal import stft
    _,_,z=stft(audio,fs=SR,window="hann",nperseg=400,noverlap=240,nfft=512,boundary=None,padded=False)
    mel=np.log(np.maximum(MEL_BANK@(np.abs(z).astype(np.float32)**2),1e-10))
    old,new=np.linspace(0,1,mel.shape[1]),np.linspace(0,1,FRAMES)
    mel=np.stack([np.interp(new,old,row) for row in mel])
    mel=np.clip((mel-mel.mean())/max(float(mel.std()),1e-4),-5,5)
    return torch.from_numpy(mel.astype(np.float32)).unsqueeze(0)
