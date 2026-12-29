"""Research-only acoustic dog-growl event classifier, not a threat classifier."""
import csv, hashlib, json, random, re, time, wave
from collections import defaultdict
from math import gcd
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly, stft
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA=Path("/mnt/awarespan-training-data/datasets/candidates/dog-play-pant-zenodo18972388")
AUDIO=DATA/"extracted_audio/03 Play session recordings"
ANN=DATA/"extracted_annotations/04 Annotations/SecondLayer"
OUT=Path("/mnt/awarespan-training-data/runs/awarespan/dog-growl-audio-event-20261220-r1")
SAMPLE_RATE=16000
CLIP_SECONDS=1.5
N_MELS=64
N_FRAMES=128
SEED=20261220
TEST_DOGS={"02"}
VAL_DOGS={"06"}
POS="Growl"
NEG={"Pant","Whine","Grunt","Bark/yelp","Cough/woof","Sneeze","Moan","Shake","Other"}
EXPECTED_BYTES=376734434
EXPECTED_MD5="655f4ea80ebdc1c2cd5ac0c7eee4b5d3"

def digest(path, algo="sha256"):
    h=hashlib.new(algo)
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def read_audio(path):
    with wave.open(str(path),"rb") as w:
        ch,width,sr,n=w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes()
        raw=w.readframes(n)
    if width==2: x=np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768.0
    elif width==4: x=np.frombuffer(raw,dtype="<i4").astype(np.float32)/2147483648.0
    else: raise ValueError(f"unsupported PCM width={width}: {path}")
    if ch>1: x=x.reshape(-1,ch).mean(1)
    if sr!=SAMPLE_RATE:
        g=gcd(sr,SAMPLE_RATE);x=resample_poly(x,SAMPLE_RATE//g,sr//g).astype(np.float32)
    return np.clip(x,-1,1)

def mel_bank():
    def mel(h): return 2595*np.log10(1+np.asarray(h)/700)
    hz=700*(10**(np.linspace(mel(80),mel(7600),N_MELS+2)/2595)-1)
    bins=np.floor(513*hz/SAMPLE_RATE).astype(int)
    bank=np.zeros((N_MELS,257),np.float32)
    for m in range(1,N_MELS+1):
        l,c,r=bins[m-1:m+2];c=max(c,l+1);r=max(r,c+1)
        for k in range(l,min(c,257)): bank[m-1,k]=(k-l)/max(c-l,1)
        for k in range(c,min(r,257)): bank[m-1,k]=(r-k)/max(r-c,1)
    return bank
BANK=mel_bank()

def feature(audio, center):
    half=int(CLIP_SECONDS*SAMPLE_RATE/2);c=int(center*SAMPLE_RATE)
    a,b=c-half,c+half
    left,right=max(0,-a),max(0,b-len(audio))
    seg=audio[max(0,a):min(len(audio),b)]
    if left or right: seg=np.pad(seg,(left,right))
    if len(seg)!=2*half: raise ValueError("bad crop length")
    _,_,z=stft(seg,fs=SAMPLE_RATE,window="hann",nperseg=400,noverlap=240,nfft=512,boundary=None,padded=False)
    lm=np.log(np.maximum(BANK@(np.abs(z).astype(np.float32)**2),1e-10))
    old=np.linspace(0,1,lm.shape[1]);new=np.linspace(0,1,N_FRAMES)
    lm=np.stack([np.interp(new,old,row) for row in lm])
    return np.clip((lm-lm.mean())/max(float(lm.std()),1e-4),-5,5).astype(np.float32)

def read_events():
    wavs={p.stem:p for p in AUDIO.rglob("*.wav") if "__MACOSX" not in p.parts and p.name.startswith("P-")}
    out=[]
    for table in sorted(ANN.glob("*.Table")):
        wav=wavs.get(table.stem)
        if wav is None: raise FileNotFoundError(f"audio missing for {table.name}")
        dog_id=table.stem.split("-")[1]
        with table.open(newline="", encoding="utf-8-sig") as f:
            reader=csv.DictReader(f,delimiter=chr(9))
            reader.fieldnames=[(k or "").strip().lstrip(chr(65279)) for k in (reader.fieldnames or [])]
            for r in reader:
                if r.get("tier","").strip()!="calls": continue
                lab=r.get("text","").strip()
                if lab!=POS and lab not in NEG: continue
                start,end=float(r["tmin"]),float(r["tmax"])
                if end<=start: continue
                out.append({"dog_id":dog_id,"audio":str(wav),"start":start,"end":end,
                            "label":lab,"target":int(lab==POS)})
    if sum(e["target"] for e in out)!=198: raise ValueError("expected 198 growl annotations")
    return out

def choose_samples(events):
    rng=random.Random(SEED);dogs=defaultdict(list)
    for e in events: dogs[e["dog_id"]].append(e)
    chosen=[];groups={}
    for dog,ev in sorted(dogs.items()):
        split="test" if dog in TEST_DOGS else "val" if dog in VAL_DOGS else "train"
        pos=[e for e in ev if e["target"]==1]
        neg=[e for e in ev if e["target"]==0];rng.shuffle(neg)
        nneg=min(len(neg),len(pos) if pos else (8 if split=="train" else 0))
        part=pos+neg[:nneg];rng.shuffle(part)
        chosen.extend([{**e,"split":split} for e in part])
        groups[dog]={"split":split,"positive":len(pos),"negative_available":len(neg),"selected":len(part),"selected_negative":nneg}
    for split in ("train","val","test"):
        counts=[sum(s["split"]==split and s["target"]==t for s in chosen) for t in (0,1)]
        if min(counts)==0: raise ValueError(f"{split} lacks both classes: {counts}")
    return chosen,groups

def features_for(samples):
    byfile=defaultdict(list)
    for i,s in enumerate(samples): byfile[s["audio"]].append((i,s))
    rows=[None]*len(samples)
    for fn,items in byfile.items():
        audio=read_audio(Path(fn))
        for i,s in items: rows[i]=feature(audio,(s["start"]+s["end"])/2)
        print("FEATURED",Path(fn).name,len(items),flush=True)
    if any(x is None for x in rows): raise RuntimeError("missing features")
    return torch.from_numpy(np.stack(rows)).unsqueeze(1),torch.tensor([s["target"] for s in samples])

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c=nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.h=nn.Sequential(nn.Flatten(),nn.Dropout(.25),nn.Linear(64,2))
    def forward(self,x): return self.h(self.c(x))

def score(logits,y):
    p=logits.argmax(1);cm=[[int(((y==i)&(p==j)).sum()) for j in (0,1)] for i in (0,1)]
    tn,fp=cm[0];fn,tp=cm[1]
    r0=tn/max(tn+fp,1);r1=tp/max(tp+fn,1)
    return {"n":len(y),"accuracy":float((p==y).float().mean()),
            "balanced_accuracy":float((r0+r1)/2),"growl_precision":tp/max(tp+fp,1),
            "growl_recall":r1,"confusion_matrix":cm}

def main():
    if OUT.exists(): raise FileExistsError(f"refusing to overwrite {OUT}")
    archive=DATA/"03 Play session recordings.zip"
    if archive.stat().st_size!=EXPECTED_BYTES or digest(archive,"md5")!=EXPECTED_MD5:
        raise RuntimeError("audio archive is not checksum-verified")
    torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED)
    start=time.time();events=read_events();samples,groups=choose_samples(events)
    x,y=features_for(samples)
    ix={s:torch.tensor([i for i,r in enumerate(samples) if r["split"]==s],dtype=torch.long) for s in ("train","val","test")}
    xt,yt=x[ix["train"]],y[ix["train"]];xv,yv=x[ix["val"]],y[ix["val"]];xe,ye=x[ix["test"]],y[ix["test"]]
    model=Net();opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    loader=DataLoader(TensorDataset(xt,yt),batch_size=16,shuffle=True)
    best=-1;best_epoch=0;best_state=None;stall=0;history=[]
    for ep in range(1,41):
        model.train();losses=[]
        for xb,yb in loader:
            loss=nn.functional.cross_entropy(model(xb),yb)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): val=score(model(xv),yv)
        row={"epoch":ep,"loss":float(np.mean(losses)),"validation":val};history.append(row)
        print("EPOCH",json.dumps(row),flush=True)
        if val["balanced_accuracy"]>best+1e-6:
            best=val["balanced_accuracy"];best_epoch=ep
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stall=0
        else: stall+=1
        if stall>=8: break
    if best_state is None: raise RuntimeError("no checkpoint")
    OUT.mkdir(parents=True,exist_ok=False);model.load_state_dict(best_state)
    torch.save({"state_dict":best_state,"labels":["other_dog_call","growl_sound"],
                "sample_rate":SAMPLE_RATE,"clip_seconds":CLIP_SECONDS,"n_mels":N_MELS,"n_frames":N_FRAMES,
                "semantics":"growl acoustic event in dog-human social-play audio; not threat/aggression"},
               OUT/"candidate.pt")
    model.eval()
    with torch.no_grad(): test=score(model(xe),ye)
    test_dogs={}
    for dog in sorted({s["dog_id"] for s in samples if s["split"]=="test"}):
        ii=[i for i,s in enumerate(samples) if s["split"]=="test" and s["dog_id"]==dog]
        with torch.no_grad(): test_dogs[dog]=score(model(x[ii]),y[ii])
    report={"status":"RESEARCH_ONLY_GROWL_SOUND_EVENT_NOT_DOG_THREAT",
            "source":"Dog Play/Pant dataset, Zenodo 18972388","doi":"10.5281/zenodo.18972388",
            "license_handling":"Conservative CC BY-NC 4.0 per bundled README; Zenodo record metadata says CC BY 4.0; non-commercial only pending clarification.",
            "context":"All selected recordings are dog-human social-play sessions.",
            "target":"Growl acoustic event vs other annotated dog calls; never interpreted as threat.",
            "source_growl_events":sum(e["target"] for e in events),"selected_samples":len(samples),
            "selected_classes":{"other_dog_call":int((y==0).sum()),"growl_sound":int((y==1).sum())},
            "split_dog_ids":{s:sorted({r["dog_id"] for r in samples if r["split"]==s}) for s in ("train","val","test")},
            "group_report":groups,"best_epoch":best_epoch,
            "validation":next(r["validation"] for r in history if r["epoch"]==best_epoch),
            "test_once":test,"test_by_dog":test_dogs,"history":history,
            "archive_md5":EXPECTED_MD5,"checkpoint_sha256":digest(OUT/"candidate.pt"),
            "seconds":time.time()-start,"deployment":"NOT_DEPLOYED"}
    (OUT/"report.json").write_text(json.dumps(report,indent=2) + chr(10))
    print("DOG_GROWL_AUDIO_COMPLETE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)

if __name__=="__main__": main()
