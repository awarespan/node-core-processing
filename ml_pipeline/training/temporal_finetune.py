"""Bounded transfer-learning refinement of an existing experimental temporal head.

Use an audited local feature cache and a checksummed prior checkpoint.
The frozen encoder stays identical to the source weights. No test-set
inference, runtime promotion, network access, or physical response.
"""
import argparse
import copy
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

from .prepare_temporal_data import LABELS, audit
from .temporal_features import load_cached_feature
from .temporal_pilot import build_model, sha256


def binary_metrics(logits, targets):
    """Class order: ordinary, action of interest. Rows truth, columns prediction."""
    import torch
    guesses = logits.argmax(dim=1)
    matrix = [[int(((targets == i) & (guesses == j)).sum()) for j in range(2)] for i in range(2)]
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    if recall is None or specificity is None:
        raise ValueError('Both classes required for balanced metrics')
    return {'n': len(targets), 'accuracy': (tn + tp)/len(targets),
            'balanced_accuracy': (recall + specificity)/2,
            'ordinary_specificity': specificity, 'action_recall': recall,
            'action_precision': tp/(tp+fp) if tp+fp else None,
            'confusion_matrix': matrix,
            'loss': float(torch.nn.functional.cross_entropy(logits, targets))}


def evaluation(model, features, targets, rows):
    import torch
    model.eval()
    with torch.no_grad():
        logits = model.classify_features(features)
        clip = binary_metrics(logits, targets)
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[(row['source_id'],row['group_id'])].append(i)
        group_logits, group_y = [], []
        for indices in groups.values():
            if len(set(int(targets[i]) for i in indices)) != 1:
                raise ValueError('Inconsistent group labels')
            group_logits.append(logits[indices].mean(dim=0))
            group_y.append(targets[indices[0]])
        group = binary_metrics(torch.stack(group_logits), torch.stack(group_y))
        return {'clip':clip,'group':group}


def score(metrics):
    c = metrics['clip']
    return (c['balanced_accuracy'], c['ordinary_specificity'], -c['loss'])


def run(args):
    import torch
    from torch.nn import functional as F
    if not 1 <= args.epochs <= 8:
        raise ValueError('Fine-tuning limited to eight CPU epochs')
    if any(part in {'deployed','shared'} for part in args.output.resolve().parts):
        raise ValueError('Output may not be used for deployed weights')
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if sha256(args.weights) != args.weights_sha256.lower():
        raise ValueError('Source encoder checksum mismatch')
    if sha256(args.checkpoint) != args.checkpoint_sha256.lower():
        raise ValueError('Initial checkpoint checksum mismatch')
    with args.index.open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    audit_report = audit(args.root,rows,args.task)
    labels = sorted(LABELS[args.task])
    # Only use train and validation embeddings; test data remain untouched.
    split = {}
    for name in ('train','val'):
        chosen = [r for r in rows if r['split']==name]
        if len(chosen)>64:
            raise ValueError('Use at most 64 clips per split for the Pi pilot')
        x = torch.stack([load_cached_feature(args.cache,r,args.weights_sha256,args.frames,args.size) for r in chosen])
        y = torch.tensor([labels.index(r['label']) for r in chosen])
        split[name] = (x,y,chosen)
    model = build_model(frames=args.frames,weights_path=args.weights)
    initial = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if initial['labels'] != labels or initial['frames'] != args.frames or initial['size'] != args.size:
        raise ValueError('Checkpoint preprocessing or label mismatch')
    state=initial['state_dict']
    for name, tensor in model.state_dict().items():
        if name.startswith('encoder.') and not torch.equal(state[name],tensor):
            raise ValueError('Initial checkpoint encoder differs from cache encoder')
    model.load_state_dict(state,strict=True)
    frozen = {n:t.detach().clone() for n,t in model.state_dict().items() if n.startswith('encoder.')}
    baseline = evaluation(model,*split['val'])
    best = baseline
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    train_x,train_y,_ = split['train']
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=0.0005,weight_decay=0.02)
    weights=torch.tensor([1.5,1.0])
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        order=torch.randperm(len(train_y))
        for i in range(0,len(order),4):
            idx=order[i:i+4]
            z=F.dropout(train_x[idx],p=0.15,training=True)
            logits=model.classify_features(z)
            loss=F.cross_entropy(logits,train_y[idx],weight=weights,label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        train=evaluation(model,*split['train'])
        val=evaluation(model,*split['val'])
        history.append({'epoch':epoch,'train':train,'val':val})
        if score(val)>score(best):
            best,best_epoch,best_state=val,epoch,copy.deepcopy(model.state_dict())
    for name,tensor in model.state_dict().items():
        if name in frozen and not torch.equal(frozen[name],tensor):
            raise AssertionError('Frozen encoder modified')
    args.output.mkdir(parents=True,exist_ok=False)
    # Keep epoch zero as the reference if no refinement met the metric rule.
    torch.save({'state_dict':best_state,'labels':labels,'frames':args.frames,
                'size':args.size},args.output/'candidate.pt')
    report={'status':'experimental_head_finetune','task':args.task,
            'dataset_audit':audit_report,'baseline':baseline,'history':history,
            'selected_epoch':best_epoch,'selected_validation':best,
            'selection_rule':'balanced accuracy, then ordinary specificity, then cross-entropy',
            'config':{'epochs':args.epochs,'learning_rate':0.0005,'weight_decay':0.02,
                      'feature_dropout':0.15,'label_smoothing':0.05,
                      'class_weights':[1.5,1.0],'batch_size':4,'seed':42},
            'initial_checkpoint_sha256':args.checkpoint_sha256,
            'encoder_sha256':args.weights_sha256,'index_sha256':sha256(args.index),
            'candidate_sha256':sha256(args.output/'candidate.pt'),
            'encoder_unchanged':True,'test_evaluated':False,
            'deployment':'not_deployed',
            'note':'Tiny known validation set used for candidate selection; not independent field accuracy.'}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','index','weights','checkpoint','cache','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--weights-sha256',required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--task',choices=tuple(LABELS),required=True)
    p.add_argument('--frames',type=int,choices=(4,8),default=4)
    p.add_argument('--size',type=int,choices=(64,96,128),default=96)
    p.add_argument('--epochs',type=int,default=6)
    args=p.parse_args()
    if os.environ.get('AWARESPAN_CPU_PILOT_APPROVED')!='true':
        p.error('Review dataset research-use permission before training')
    print(json.dumps(run(args),indent=2))


if __name__=='__main__':
    main()
