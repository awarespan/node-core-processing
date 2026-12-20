"""Isolated CPU pilot for observable video events; no network or live responses.

The synthetic smoke test only verifies training mechanics, not accuracy.
A real pilot consumes a reviewed, audited local clip index and local pretrained
MobileNet weights. It never auto-promotes a model or writes deployed weights.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

from .prepare_temporal_data import LABELS, audit, local_file


def build_model(frames=8, classes=2, weights_path=None):
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v3_small

    backbone = mobilenet_v3_small(weights=None)
    if weights_path is not None:
        backbone.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))

    class TemporalClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = backbone.features
            self.encoder.requires_grad_(False)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.gru = nn.GRU(576, 64, batch_first=True)
            self.head = nn.Linear(64, classes)
            self.frames = frames

        def train(self, mode=True):
            super().train(mode)
            self.encoder.eval()  # frozen features and batchnorm statistics
            return self

        def encode(self, x):
            if x.ndim != 5 or x.shape[1] != self.frames:
                raise ValueError('Expected tensor [batch, frames, channels, height, width]')
            b, t, c, h, w = x.shape
            with torch.no_grad():
                z = self.pool(self.encoder(x.reshape(b*t, c, h, w))).flatten(1)
            return z.reshape(b, t, 576)

        def classify_features(self, z):
            if z.ndim != 3 or z.shape[1:] != (self.frames, 576):
                raise ValueError('Expected tensor [batch, frames, 576]')
            sequence, _ = self.gru(z)
            return self.head(sequence[:, -1])

        def forward(self, x):
            return self.classify_features(self.encode(x))

    return TemporalClassifier().train()


def load_clip(path, frames, size):
    import cv2
    import numpy as np
    import torch

    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < frames:
            raise ValueError(f'Not enough frames: {path.name}')
        indices = np.linspace(0, count-1, frames, dtype=int)
        output = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Video decode failed: {path.name}')
            frame = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
            output.append(frame)
    finally:
        cap.release()
    x = torch.from_numpy(np.stack(output)).permute(0, 3, 1, 2).float()/255
    mean = torch.tensor([.485, .456, .406]).view(1,3,1,1)
    std = torch.tensor([.229, .224, .225]).view(1,3,1,1)
    return (x-mean)/std


def synthetic_smoke(seed=42):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = build_model(frames=4)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
    x = torch.randn(2,4,3,64,64)
    y = torch.tensor([0,1])
    initial = model.head.weight.detach().clone()
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(v) for v in losses)
    assert not torch.equal(initial, model.head.weight.detach())
    assert all(p.grad is None for p in model.encoder.parameters())
    model.eval()
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2,2)
    return {'status':'synthetic_smoke_passed','steps':2,'losses':losses,'output_shape':list(logits.shape),'claims_real_accuracy':False,'deployment':'not_deployed'}


def sha256(path):
    d = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024), b''):
            d.update(chunk)
    return d.hexdigest()


def real_pilot(args):
    import torch
    limit = 8 if args.feature_cache is not None else 2
    if not 1 <= args.epochs <= limit or not 1 <= args.samples_per_class <= 16:
        raise ValueError(f'Pi pilot bounded to 1–{limit} epochs and 1–16 clips per class per split')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    root = args.root.resolve()
    with args.index.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    dataset_report = audit(root, rows, args.task)
    if sha256(args.weights) != args.weights_sha256.lower():
        raise ValueError('Pretrained weight checksum mismatch')
    labels = sorted(LABELS[args.task])
    rng = random.Random(args.seed)
    def sample(split):
        result = []
        for label in labels:
            candidates = [r for r in rows if r['split']==split and r['label']==label]
            rng.shuffle(candidates)
            result.extend(candidates[:args.samples_per_class])
        rng.shuffle(result)
        return result
    train, val = sample('train'), sample('val')
    model = build_model(frames=args.frames, weights_path=args.weights)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
    if args.feature_cache is not None:
        from .temporal_features import load_cached_feature
        cached = {row['path']: load_cached_feature(args.feature_cache, row,
                    args.weights_sha256, args.frames, args.size)
                  for row in train + val}
    else:
        cached = {}
    def run(split, training):
        model.train(training)
        loss_sum, good = 0., 0
        matrix = [[0 for _ in labels] for _ in labels]
        for row in split:
            z = cached.get(row['path'])
            x = None if z is not None else load_clip(local_file(root,row['path']),args.frames,args.size).unsqueeze(0)
            target = labels.index(row['label'])
            y = torch.tensor([target])
            with torch.set_grad_enabled(training):
                pred = model.classify_features(z.unsqueeze(0)) if z is not None else model(x)
                loss = torch.nn.functional.cross_entropy(pred,y)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            loss_sum += float(loss.detach())
            guess = int(pred.argmax(1).item())
            matrix[target][guess] += 1
            good += int(guess==target)
        return {'n':len(split),'loss':loss_sum/len(split),'accuracy':good/len(split),'confusion_matrix':matrix}
    history = []
    for epoch in range(args.epochs):
        history.append({'epoch':epoch+1,'train':run(train,True),'val':run(val,False)})
    report = {'status':'bounded_experimental_pilot','task':args.task,'label_order':labels,'dataset_audit':dataset_report,'history':history,'pretrained_sha256':args.weights_sha256,'index_sha256':sha256(args.index),'feature_cache_used':bool(cached),'deployment':'not_deployed','note':'Small pilot is not a field-accuracy estimate; untouched test data reserved for later review.'}
    # Do not store training artifacts in the deployed model directory.
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('Use a new output location for each pilot')
    if 'deployed' in out.parts or 'shared' in out.parts:
        raise ValueError('Output cannot be under deployed/shared model paths')
    out.mkdir(parents=True)
    torch.save({'state_dict':model.state_dict(),'labels':labels,'frames':args.frames,'size':args.size},out/'pilot.pt')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('smoke')
    pilot = sub.add_parser('pilot')
    pilot.add_argument('--task', choices=tuple(LABELS),required=True)
    for field in ('root','index','weights','output'):
        pilot.add_argument('--'+field,type=Path,required=True)
    pilot.add_argument('--weights-sha256',required=True)
    pilot.add_argument('--feature-cache',type=Path)
    pilot.add_argument('--epochs',type=int,default=1)
    pilot.add_argument('--samples-per-class',type=int,default=4)
    pilot.add_argument('--frames',type=int,choices=(4,8),default=4)
    pilot.add_argument('--size',type=int,choices=(64,96,128),default=96)
    pilot.add_argument('--seed',type=int,default=42)
    args = parser.parse_args()
    if args.command=='pilot' and os.environ.get('AWARESPAN_CPU_PILOT_APPROVED')!='true':
        parser.error('Explicitly review local dataset permissions and set AWARESPAN_CPU_PILOT_APPROVED=true before a real pilot')
    print(json.dumps(synthetic_smoke() if args.command=='smoke' else real_pilot(args),indent=2))


if __name__ == '__main__':
    main()
