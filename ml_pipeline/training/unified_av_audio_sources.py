"""Lazy WAV adapters for common AWARESPAN multi-task audio training."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, stft
from torch.utils.data import Dataset
from ml_pipeline.training.unified_av_data import AVTrainingSample, WindowTime

SR, MEL, FRAMES, SECONDS = 16000, 64, 128, 1.5
ACTIVITY = ["alerting to sounds","begging for food","playing with human","playing with other animals","playing with toy","rest","seeking attention","taking shower"]
ENVIRONMENT = ["bathroom","indoor (general)","near door","near other animals","near window","on grass","vehicle interior"]
AROUSAL, VALENCE = ["low","medium","high"], ["negative","neutral","positive"]


def _mel_bank():
    mel=lambda h:2595*np.log10(1+h/700)
    hz=700*(10**(np.linspace(mel(80),mel(7600),MEL+2)/2595)-1)
    bins=np.floor(513*hz/SR).astype(int); bank=np.zeros((MEL,257),np.float32)
    for m in range(1,MEL+1):
        l,c,r=bins[m-1:m+2];c=max(c,l+1);r=max(r,c+1)
        for k in range(l,min(c,257)):bank[m-1,k]=(k-l)/max(c-l,1)
        for k in range(c,min(r,257)):bank[m-1,k]=(r-k)/max(r-c,1)
    return bank
MEL_BANK=_mel_bank()


def wav_logmel(path: str | Path) -> torch.Tensor:
    audio,rate=sf.read(str(path),dtype="float32",always_2d=True)
    if audio.size==0 or not np.isfinite(audio).all() or not 8000<=rate<=192000:
        raise ValueError(f"invalid audio: {path}")
    audio=audio.mean(axis=1)
    if rate!=SR:audio=resample_poly(audio,SR,rate).astype(np.float32)
    size=int(SECONDS*SR)
    if len(audio)<size:audio=np.pad(audio,(0,size-len(audio)))
    elif len(audio)>size:
        start=(len(audio)-size)//2;audio=audio[start:start+size]
    _,_,z=stft(audio,fs=SR,window="hann",nperseg=400,noverlap=240,nfft=512,boundary=None,padded=False)
    mel=np.log(np.maximum(MEL_BANK@(np.abs(z).astype(np.float32)**2),1e-10))
    old,new=np.linspace(0,1,mel.shape[1]),np.linspace(0,1,FRAMES)
    mel=np.stack([np.interp(new,old,row) for row in mel])
    mel=np.clip((mel-mel.mean())/max(float(mel.std()),1e-4),-5,5)
    return torch.from_numpy(mel.astype(np.float32)).unsqueeze(0)


class AudioCSVAdapter(Dataset):
    """Lazy decoder yielding audio-only canonical samples and task definitions."""
    def __init__(self, rows, dataset_id, label_names):
        self.rows, self.dataset_id, self.label_names = rows, dataset_id, label_names
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        row=self.rows[index]
        labels={k:int(row[k]) for k in self.label_names}
        return AVTrainingSample(
            dataset_id=self.dataset_id,source_id=row["source_id"],source_group=row["source_group"],
            split=row["split"],audio_features=wav_logmel(row["path"]),video_frames=None,
            audio_time=WindowTime(0,int(SECONDS*1000)),video_time=None,labels=labels,
            label_masks={k:bool(row.get(k+"_valid",True)) for k in self.label_names},event_id=None)


def _read_csv(path):
    with Path(path).open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def barkopedia_adapter(root: str | Path):
    from ml_pipeline.training.unified_av_multitask import TaskSpec
    root=Path(root);rows=[]
    for split,folder,filename in (("train","train","train_label.csv"),("val","validation","valid_labels.csv")):
        for r in _read_csv(root/folder/filename):
            aid=r["audio_id"].strip()
            act=r["activity"].strip().lower()
            env=r.get("environement","").strip().lower()
            if env=="indoor":env="indoor (general)"
            if act not in ACTIVITY:raise ValueError(f"unknown activity {act!r}")
            path=root/"audio"/folder/(aid+".wav")
            if not path.is_file():raise FileNotFoundError(path)
            valid=env in ENVIRONMENT
            rows.append({"path":path,"source_id":split+":"+aid,"source_group":"barkopedia:"+split+":"+aid,"split":split,
                "barkopedia_activity":ACTIVITY.index(act),
                "barkopedia_environment":ENVIRONMENT.index(env) if valid else 0,
                "barkopedia_environment_valid":valid})
    adapter=AudioCSVAdapter(rows,"barkopedia-dog-activity-environment-v1",
        ("barkopedia_activity","barkopedia_environment"))
    tasks=[TaskSpec("barkopedia_activity",len(ACTIVITY),"audio"),
           TaskSpec("barkopedia_environment",len(ENVIRONMENT),"audio")]
    return adapter,tasks


def emotionalcanines_adapter(root: str | Path):
    from ml_pipeline.training.unified_av_multitask import TaskSpec
    root=Path(root);rows=[]
    for breed in ("husky","shiba"):
        for src_split in ("train","validation"):
            split="val" if src_split=="validation" else "train"
            for r in _read_csv(root/f"{breed}_{src_split}_labels.csv"):
                aid=r["audio_id"].strip()
                ar,ve=r["arousal"].strip().lower(),r["valence"].strip().lower()
                if ar not in AROUSAL or ve not in VALENCE:raise ValueError("unknown affect label")
                path=root/src_split/breed/(aid+".wav")
                if not path.is_file():raise FileNotFoundError(path)
                rows.append({"path":path,"source_id":breed+":"+aid,
                    "source_group":"emotionalcanines:"+split+":"+breed+":"+aid,"split":split,
                    "emotionalcanines_arousal":AROUSAL.index(ar),
                    "emotionalcanines_valence":VALENCE.index(ve)})
    adapter=AudioCSVAdapter(rows,"emotionalcanines-vocal-affect-v1",
        ("emotionalcanines_arousal","emotionalcanines_valence"))
    tasks=[TaskSpec("emotionalcanines_arousal",len(AROUSAL),"audio"),
           TaskSpec("emotionalcanines_valence",len(VALENCE),"audio")]
    return adapter,tasks


class DogPlayGrowlAdapter(Dataset):
    """Dog-wise growl-vs-other-call windows; all source clips are social play."""
    def __init__(self, rows):
        self.rows=rows

    def __len__(self): return len(self.rows)

    def __getitem__(self,index):
        from ml_pipeline.training import dog_growl_audio_research as source
        row=self.rows[index]
        audio=source.read_audio(Path(row["audio"]))
        centre=(float(row["start"])+float(row["end"]))/2.0
        features=source.feature(audio,centre)
        start=max(0,int((centre-SECONDS/2)*1000))
        return AVTrainingSample(
            dataset_id="dog-play-pant-zenodo18972388-v1",
            source_id=Path(row["audio"]).stem,
            source_group="dogplay-dog:"+str(row["dog_id"]),
            split=row["split"],audio_features=torch.from_numpy(features).unsqueeze(0),
            video_frames=None,audio_time=WindowTime(start,start+int(SECONDS*1000)),
            video_time=None,labels={"dogplay_growl_sound":int(row["target"])},
            label_masks={"dogplay_growl_sound":True},event_id=None)


def dogplay_growl_adapter():
    """Use the pinned archive/checksum, annotation windows and dog-wise splits."""
    import hashlib
    from ml_pipeline.training import dog_growl_audio_research as source
    from ml_pipeline.training.unified_av_multitask import TaskSpec
    archive=source.DATA/"03 Play session recordings.zip"
    if not archive.is_file() or archive.stat().st_size!=source.EXPECTED_BYTES:
        raise ValueError("Dog Play/Pant archive size does not match manifest")
    digest=hashlib.md5(archive.read_bytes()).hexdigest()
    if digest!=source.EXPECTED_MD5:
        raise ValueError("Dog Play/Pant archive checksum mismatch")
    events=source.read_events()
    rows,groups=source.choose_samples(events)
    if sum(x["target"] for x in events)!=198:
        raise ValueError("unexpected annotated growl count")
    adapter=DogPlayGrowlAdapter(rows)
    return adapter,[TaskSpec("dogplay_growl_sound",2,"audio")],{
        "archive_md5":digest,"annotated_growls":198,"selected_windows":len(rows),
        "split_counts":{s:sum(x["split"]==s for x in rows) for s in ("train","val","test")},
        "dog_groups":groups,
        "semantic_scope":"growl sound vs other dog calls in human-dog social play; not aggression or threat",
        "license":"CC BY-NC 4.0 applied pending conflict resolution",
    }
