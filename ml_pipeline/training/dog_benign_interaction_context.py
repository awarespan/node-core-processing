"""PRS paired human-dog benign interaction context baseline; NOT a threat classifier."""
import csv,json,hashlib,random,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

ROOT=Path('/mnt/awarespan-training-data/datasets/registered/prs-dog-interaction-skeletons-ccby4-v1')
OUT=Path('/mnt/awarespan-training-data/runs/awarespan/dog-benign-interaction-4class-20261219-r1')
CLASSES=['hand_feeding','no_interaction','petting','playing_together']
NFRAMES=32; FDIM=110

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def make_groups(rows):
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x: parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        x,y=find(a),find(b)
        if x!=y: parent[y]=x
    for r in rows:
        union('dog:'+r['dog_id'],'person:'+r['person_id'])
        union('dog:'+r['dog_id'],'video:'+r['source_video_id'])
    return np.asarray([find('dog:'+r['dog_id']) for r in rows])

def split_groups(y,g):
    keys=list(set(g)); best=None
    for seed in range(10000):
        order=keys.copy(); random.Random(seed).shuffle(order)
        test=[]; val=[]
        for k in order:
            if len(test)<round(.15*len(y)): test.extend(np.where(g==k)[0].tolist())
        used=set(g[test])
        for k in order:
            if k not in used and len(val)<round(.15*len(y)): val.extend(np.where(g==k)[0].tolist())
        test=np.asarray(sorted(test)); val=np.asarray(sorted(val))
        train=np.asarray(sorted(set(range(len(y)))-set(test)-set(val)))
        if not all(len(set(y[z]))==len(CLASSES) for z in (train,val,test)): continue
        score=sum(abs(float(np.mean(y[z]==c))-.25) for z in (train,val,test) for c in range(4))
        score+=sum(abs(len(z)/len(y)-q) for z,q in zip((train,val,test),(.70,.15,.15)))
        if best is None or score<best[0]: best=(score,(train,val,test),seed)
        if score<.23: break
    if best is None: raise RuntimeError('No split with all four classes and dog/person/video-disjoint groups')
    return best[1],best[2]

def feature(row):
    p=ROOT/'data/skeletons_generated'/('interaction_'+row['clip_id']+'.npz')
    with np.load(p,allow_pickle=False) as z:
        sk=z['skeletons'].astype(np.float32)
        bx=z['boxes'].astype(np.float32)
    n=sk.shape[1]
    if n<2 or sk.shape[0]!=2: raise ValueError('bad sequence '+row['clip_id'])
    q=np.linspace(0,n-1,NFRAMES);lo=np.floor(q).astype(int);hi=np.ceil(q).astype(int);a=(q-lo).astype(np.float32)
    ss=sk[:,lo]*(1-a[None,:,None,None])+sk[:,hi]*a[None,:,None,None]
    bb=bx[:,lo]*(1-a[None,:,None])+bx[:,hi]*a[None,:,None]
    out=np.zeros((NFRAMES,FDIM),np.float32)
    for t in range(NFRAMES):
        info=[]
        for stream in (0,1):
            b=bb[stream,t];x1,y1,x2,y2,score=b
            ok=np.isfinite(b).all() and score>.05 and x2>x1 and y2>y1
            if ok:
                w=max(float(x2-x1),2);h=max(float(y2-y1),2);j=ss[stream,t]
                conf=np.clip(np.nan_to_num(j[:,2],nan=0),0,1)
                x=np.clip((j[:,0]-(x1+x2)/2)/w,-3,3)
                y=np.clip((j[:,1]-(y1+y2)/2)/h,-3,3)
                x=np.where(conf>.02,x,0);y=np.where(conf>.02,y,0)
                out[t,stream*51:(stream+1)*51]=np.stack((x,y,conf),1).reshape(-1)
                info.append((True,(x1+x2)/2,(y1+y2)/2,w,h
,float(np.clip(score,0,1))))
            else: info.append((False,0,0,1,1,0))
        person,dog=info
        if person[0] and dog[0]:
            out[t,102]=np.clip((dog[1]-person[1])/person[3],-5,5)
            out[t,103]=np.clip((dog[2]-person[2])/person[4],-5,5)
            out[t,104]=np.clip(np.log(dog[3]/person[3]),-4,4)
            out[t,105]=np.clip(np.log(dog[4]/person[4]),-4,4)
        out[t,106:110]=[person[5],dog[5],float(person[0]),float(dog[0])]
    return out

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(FDIM,64,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Dropout(.25),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,4))
    def forward(self,x):
        _,h=self.gru(x)
        return self.head(torch.cat((h[-2],h[-1]),1))

def main():
    if OUT.exists(): raise FileExistsError(OUT)
    torch.set_num_threads(1); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    rows=[r for r in csv.DictReader((ROOT/'clips.csv').open()) if r['valid']=='1' and r['interaction'] in CLASSES]
    if len(rows)!=144: raise RuntimeError('expected 144 valid clips, got '+str(len(rows)))
    y=np.asarray([CLASSES.index(r['interaction']) for r in rows]); g=make_groups(rows)
    (train,val,test),seed=split_groups(y,g)
    assert not(set(g[train])&set(g[val]) or set(g[train])&set(g[test]) or set(g[val])&set(g[test]))
    splits={n:{'clips':len(ix),'groups':len(set(g[ix])),'classes':dict(zip(CLASSES,np.bincount(y[ix],minlength=4).tolist()))} for n,ix in [('train',train),('validation',val),('test',test)]}
    print('SPLITS',json.dumps(splits),flush=True)
    X=torch.tensor(np.stack([feature(r) for r in rows])); Y=torch.tensor(y).long()
    if not bool(torch.isfinite(X).all()): raise RuntimeError('nonfinite features')
    print('FEATURES',tuple(X.shape),flush=True)
    counts=np.bincount(y[train],minlength=4)
    weights=torch.tensor(len(train)/(4*counts),dtype=torch.float32)
    model=Model(); opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
    loader=DataLoader(TensorDataset(X[train],Y[train]),batch_size=16,shuffle=True)
    best=-1; state=None; best_epoch=0; stall=0; history=[]; started=time.time()
    for ep in range(1,61):
        model.train(); losses=[]
        for xb,yb in loader:
            loss=nn.functional.cross_entropy(model(xb),yb,weight=weights,label_smoothing=.035)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): pred=model(X[val]).argmax(1).numpy()
        rec=[float((pred[y[val]==c]==c).mean()) for c in range(4)]
        bal=float(np.mean(rec)); row={'epoch':ep,'train_loss':float(np.mean(losses)),'val_accuracy':float((pred==y[val]).mean()),'val_balanced_accuracy':bal,'val_recall':dict(zip(CLASSES,rec))}
        history.append(row);print('EPOCH',json.dumps(row),flush=True)
        if bal>best+1e-6:
            best=bal;best_epoch=ep;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stall=0
        else: stall+=1
        if stall>=10: break
    OUT.mkdir(parents=True);model.load_state_dict(state)
    torch.save({'state_dict':state,'classes':CLASSES,'frames':NFRAMES,'feature_dim':FDIM,'stream_order':'person then dog'},OUT/'candidate.pt')
    model.eval()
    with torch.no_grad(): pred=model(X[test]).argmax(1).numpy()
    cm=np.zeros((4,4),dtype=int)
    for a,b in zip(y[test],pred): cm[a,b]+=1
    rec=np.diag(cm)/cm.sum(1); prec=np.divide(np.diag(cm),cm.sum(0),out=np.zeros(4),where=cm.sum(0)>0)
    report={'status':'auxiliary_benign_interaction_context_not_threat_detector','classes':CLASSES,'split_seed':seed,'splits':splits,'grouping':'connected components of dog_id, person_id and source_video_id','best_epoch':best_epoch,'validation_balanced_accuracy':best,'test_accuracy':float((pred==y[test]).mean()),'test_balanced_accuracy':float(rec.mean()),'test_recall':dict(zip(CLASSES,rec.tolist())),'test_precision':dict(zip(CLASSES,prec.tolist())),'confusion_matrix':cm.tolist(),'history':history,'source_manifest_sha256':sha(ROOT/'clips.csv'),'dataset_registry_sha256':sha(ROOT/'dataset_registry.json'),'checkpoint_sha256':sha(OUT/'candidate.pt'),'seconds':time.time()-started,'raw_mp4_acquired':False,'threat_positive_examples':0,'deployment':'not_deployed'}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DOG_INTERACTION_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)

if __name__=='__main__': main()
