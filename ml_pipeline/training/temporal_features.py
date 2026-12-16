"""Bounded, resumable extraction of frozen MobileNet video embeddings.

Features stay local, bound to exact media and encoder hashes, preprocessing
version, frame count and input size. Held-out test clips are never extracted.
"""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .prepare_temporal_data import audit, local_file
from .temporal_pilot import build_model, load_clip, sha256

VERSION = 'mobilenet-v3-small-imagenet-rgb-uniform-v1'


def cache_path(root, row, weights_hash, frames, size):
    key = hashlib.sha256(json.dumps([VERSION, row['sha256'], weights_hash.lower(),
                                     frames, size], separators=(',', ':')).encode()).hexdigest()
    return Path(root) / (key + '.npy')


def load_cached_feature(root, row, weights_hash, frames, size):
    import numpy as np
    import torch
    path = cache_path(root, row, weights_hash, frames, size)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Missing cached embedding: {row["path"]}')
    z = np.load(path, allow_pickle=False)
    if z.shape != (frames, 576) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError(f'Invalid cached embedding: {row["path"]}')
    return torch.from_numpy(z)


def prepare(root, rows, weights, weights_hash, cache, frames, size, limit):
    import numpy as np
    import torch
    if not 1 <= limit <= 8:
        raise ValueError('Use a bounded extraction batch of 1 to 8 clips')
    if sha256(weights) != weights_hash.lower():
        raise ValueError('Pretrained weight checksum mismatch')
    torch.set_num_threads(1)
    cache = Path(cache).resolve()
    if 'deployed' in cache.parts or 'shared' in cache.parts:
        raise ValueError('Cache must be outside deployed/shared paths')
    cache.mkdir(parents=True, exist_ok=True)
    target_rows = [r for r in rows if r['split'] in ('train', 'val')]
    pending = []
    for row in target_rows:
        path = cache_path(cache, row, weights_hash, frames, size)
        if path.exists() or path.is_symlink():
            load_cached_feature(cache, row, weights_hash, frames, size)
        else:
            pending.append(row)
    if pending:
        model = build_model(frames=frames, weights_path=weights).eval()
        for row in pending[:limit]:
            with torch.no_grad():
                z = model.encode(load_clip(local_file(root, row['path']),
                                           frames, size).unsqueeze(0))[0].numpy()
            if z.shape != (frames, 576) or not np.isfinite(z).all():
                raise ValueError('Invalid encoder output')
            dest = cache_path(cache, row, weights_hash, frames, size)
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
                    tmp = Path(f.name)
                    np.save(f, z, allow_pickle=False)
                if dest.exists():
                    raise FileExistsError(dest)
                tmp.rename(dest)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            print('Cached', row['path'], flush=True)
    ready = sum(cache_path(cache,r,weights_hash,frames,size).is_file() for r in target_rows)
    return {'clip_count': len(target_rows), 'cached': ready,
            'remaining': len(target_rows)-ready, 'test_extracted': False,
            'frames': frames, 'size': size, 'version': VERSION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'index', 'weights', 'cache'):
        parser.add_argument('--'+field, type=Path, required=True)
    parser.add_argument('--weights-sha256', required=True)
    parser.add_argument('--task', choices=('human','dog'), required=True)
    parser.add_argument('--frames', type=int, choices=(4,8), default=4)
    parser.add_argument('--size', type=int, choices=(64,96,128), default=96)
    parser.add_argument('--limit', type=int, default=4)
    a = parser.parse_args()
    if os.environ.get('AWARESPAN_CPU_PILOT_APPROVED') != 'true':
        parser.error('Review local dataset permissions before extraction')
    with a.index.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    audit(a.root, rows, a.task)
    print(json.dumps(prepare(a.root, rows, a.weights, a.weights_sha256,
                             a.cache, a.frames, a.size, a.limit), indent=2))


if __name__ == '__main__':
    main()
