"""Compare two frozen video encoders on the same group-disjoint validation subset."""
import argparse,csv,hashlib,json,random,time
from pathlib import Path
from .full_airtlab_benchmark import guard, ENCODER_SHA
from .prepare_temporal_data import audit,local_file
from .temporal_features import load_cached_feature
from .temporal_finetune import binary_metrics

def run(data,output):
    import cv2,numpy as np,torch
    from torchvision.models.video import s3d,S3D_Weights
    import re
    torch.set_num_threads(1);torch.manual_seed(42)
    if output.exists(): raise FileExistsError(output)
    guard(data)
    root=data/'raw/airtlab/violence-detection-dataset'
    rows=list(csv.DictReader((data/'manifests/full-airtlab.csv').open(newline='')))
    audit(root,rows,'human')
    # At most one view of each recorded action; fixed seed, fixed per-class counts.
    rng=random.Random(42);selected=[]
    labels=['ordinary_activity','violent_action']
    for split,n in [('train',12),('val',6)]:
        for label in labels:
            groups={}
            for r in rows:
                if r['split']==split and r['label']==label: groups.setdefault(r['group_id'],[]).append(r)
            keys=sorted(groups);rng.shuffle(keys)
            for k in keys[:n]: selected.append(rng.choice(groups[k]))
    assert len(selected)==36
    w=S3D_Weights.DEFAULT
    url=w.url
    if not url.startswith('https://download.pytorch.org/models/'): raise ValueError('Unexpected model source')
    name=url.rsplit('/',1)[-1]
    prefix=re.search(r'-([0-9a-f]{8,64})\.pth$',name).group(1)
    path=data/'weights'/name
    if not path.exists():
        tmp=path.with_suffix('.download')
        torch.hub.download_url_to_file(url,str(tmp),hash_prefix=prefix,progress=False)
        if tmp.stat().st_size>40*1024**2: raise ValueError('Unexpected weight size')
        tmp.rename(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(prefix): raise ValueError('Pretrained weight checksum mismatch')
    model=s3d(weights=None);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
    mobilenet=[];video=[];times=[]
    for r in selected:
        guard(data)
        cap=cv2.VideoCapture(str(local_file(root,r['path'])))
        try:
            length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if length<16: raise ValueError('Insufficient frames')
            frames=[]
            for i in np.linspace(0,length-1,16,dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(i));ok,frame=cap.read()
                if not ok: raise ValueError('Decode failed')
                frames.append(cv2.cvtColor(cv2.resize(frame,(256,256)),cv2.COLOR_BGR2RGB))
        finally: cap.release()
        x=w.transforms()(torch.from_numpy(np.stack(frames)).permute(0,3,1,2)).unsqueeze(0)
        t=time.perf_counter()
        with torch.no_grad(): z=model.features(x).mean(dim=(2,3,4))[0]
        times.append((time.perf_counter()-t)*1000)
        if not torch.isfinite(z).all(): raise ValueError('Invalid S3D embedding')
        video.append(z)
        mobilenet.append(load_cached_feature(data/'processed/temporal-features',r,ENCODER_SHA,4,96).mean(dim=0))
        print('Encoded',r['path'],round(times[-1],1),'ms',flush=True)
    y=torch.tensor([labels.index(r['label']) for r in selected])
    def fit(features):
        x=torch.stack(features)
        train=x[:24];val=x[24:]
        mean=train.mean(0);std=train.std(0).clamp(min=.001)
        train=((train-mean)/std).clamp(-10,10);val=((val-mean)/std).clamp(-10,10)
        torch.manual_seed(42);head=torch.nn.Linear(x.shape[1],2)
        opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.05)
        for _ in range(100):
            opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(train),y[:24]);loss.backward();opt.step()
        with torch.no_grad(): return binary_metrics(head(val),y[24:])
    result={'status':'exploratory_research_only','weights_source':url,'weights_sha256':digest,'train_clips':24,'validation_clips':12,'selected_rows':selected,'mobilenet_mean_pool_linear':fit(mobilenet),'s3d_16frame_linear':fit(video),'s3d_median_encoder_ms':float(np.median(times)),'note':'Same subset and linear heads; different frame counts and resolutions; not a comparison with full GRU benchmark. Internal AIRTlab validation only, no test clips or production deployment.'}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print('COMPARISON_COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.data.resolve(),a.output.resolve())
