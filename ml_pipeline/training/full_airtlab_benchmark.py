"""Bounded, research-only CPU experiment using the complete pinned AIRTlab index."""
import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .prepare_temporal_data import audit, local_file
from .temporal_features import prepare, load_cached_feature
from .temporal_pilot import build_model, load_clip, sha256
from .temporal_finetune import evaluation, score

ENCODER_SHA = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
BASE_SHA = '1ccc05dbec85c7e2330a5f93ff35bfe20fb64bc2c8b32448a71177df81435535'

def guard(data):
    if shutil.disk_usage(data).free < 4 * 1024**3:
        raise RuntimeError('4 GiB storage reserve reached')
    mem = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    if mem < 1800000:
        raise RuntimeError('RAM safety floor reached')
    subprocess.run(['systemctl','is-active','--quiet','awarespan-node.service'],check=True)

def run(data, output, epochs):
    import torch
    from torch.nn import functional as F
    if os.environ.get('AWARESPAN_CPU_PILOT_APPROVED') != 'true':
        raise RuntimeError('Local research experiment must be explicitly approved')
    data, output = data.resolve(), output.resolve()
    if not output.is_relative_to(data/'training-runs') or output.exists():
        raise ValueError('Use a new isolated training-runs output directory')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    root=data/'raw/airtlab/violence-detection-dataset'
    idx=data/'manifests/full-airtlab.csv'
    weights=data/'weights/mobilenet_v3_small-047dcff4.pth'
    prior=data/'training-runs/expanded-human-finetune-03/candidate.pt'
    cache=data/'processed/temporal-features'
    labels=['ordinary_activity','violent_action']
    rows=list(csv.DictReader(idx.open(newline='')))
    report=audit(root,rows,'human')
    if report['clip_count']!=350 or report['source_groups']!=175:
        raise ValueError('Full pinned dataset expected')
    if sha256(weights)!=ENCODER_SHA or sha256(prior)!=BASE_SHA:
        raise ValueError('Invalid local pretrained artifacts')
    guard(data)
    start=time.monotonic()
    while True:
        guard(data)
        progress=prepare(root,rows,weights,ENCODER_SHA,cache,4,96,8)
        print(json.dumps(progress),flush=True)
        if not progress['remaining']: break
    split={}
    for name in ('train','val'):
        selected=[r for r in rows if r['split']==name]
        x=torch.stack([load_cached_feature(cache,r,ENCODER_SHA,4,96) for r in selected])
        y=torch.tensor([labels.index(r['label']) for r in selected])
        split[name]=(x,y,selected)
    model=build_model(frames=4,weights_path=weights)
    old=torch.load(prior,map_location='cpu',weights_only=True)
    if old['labels']!=labels or old['frames']!=4 or old['size']!=96:
        raise ValueError('Prior metadata mismatch')
    for n,t in model.state_dict().items():
        if n.startswith('encoder.') and not torch.equal(t,old['state_dict'][n]):
            raise ValueError('Prior encoder mismatch')
    model.load_state_dict(old['state_dict'])
    frozen={n:t.clone() for n,t in model.state_dict().items() if n.startswith('encoder.')}
    baseline=evaluation(model,*split['val'])
    best, best_state, best_epoch=baseline,copy.deepcopy(model.state_dict()),0
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0005,weight_decay=.02)
    x,y,_=split['train']
    counts=torch.bincount(y,minlength=2).float()
    balance=counts.sum()/(2*counts)
    history=[]
    for epoch in range(1,epochs+1):
        guard(data)
        model.train()
        order=torch.randperm(len(y))
        for batch in order.split(8):
            logits=model.classify_features(F.dropout(x[batch],p=.15,training=True))
            loss=F.cross_entropy(logits,y[batch],weight=balance,label_smoothing=.05)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        val=evaluation(model,*split['val'])
        history.append({'epoch':epoch,'train':evaluation(model,*split['train']),'val':val})
        print(json.dumps(history[-1]),flush=True)
        if score(val)>score(best):
            best,best_state,best_epoch=val,copy.deepcopy(model.state_dict()),epoch
    for n,t in model.state_dict().items():
        if n in frozen and not torch.equal(t,frozen[n]):
            raise RuntimeError('Frozen encoder changed')
    # Freeze the selected checkpoint before touching the reserved test clips.
    output.mkdir(parents=True,exist_ok=False)
    torch.save({'state_dict':best_state,'labels':labels,'frames':4,'size':96},output/'candidate.pt')
    model.load_state_dict(best_state);model.eval()
    selected=[r for r in rows if r['split']=='test']
    z=[]
    with torch.no_grad():
        for row in selected:
            guard(data)
            z.append(model.encode(load_clip(local_file(root,row['path']),4,96).unsqueeze(0))[0])
    test=evaluation(model,torch.stack(z),torch.tensor([labels.index(r['label']) for r in selected]),selected)
    result={'status':'research_only_not_deployed','dataset_audit':report,'index_sha256':sha256(idx),'pretrained_sha256':ENCODER_SHA,'baseline_checkpoint_sha256':BASE_SHA,'baseline_validation':baseline,'history':history,'selected_epoch':best_epoch,'selected_validation':best,'held_out_test':test,'candidate_sha256':sha256(output/'candidate.pt'),'seconds':time.monotonic()-start,'note':'Test results are within a single staged source, not independent field performance; no alert or actuator integration.'}
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('BENCHMARK_COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,choices=range(1,9),default=6)
    a=parser.parse_args()
    run(a.data,a.output,a.epochs)
