"""Acquire the pinned AIRTlab academic dataset into explicitly selected storage.

Never writes in the repository. Default is a metadata-only acquisition plan.
"""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

REPO = 'airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos'
REVISION = '1f7747e104301ccaa82ef5a2f6804b51ced1c398'
PREFIX = 'violence-detection-dataset'
RESERVE = 4 * 1024**3
ENCODER_NAME = 'mobilenet_v3_small-047dcff4.pth'
ENCODER_URL = 'https://download.pytorch.org/models/' + ENCODER_NAME
ENCODER_SIZE = 10_306_551
ENCODER_SHA256 = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(
        url, headers={'User-Agent': 'awarespan-academic-dataset-prep'}), timeout=30)


def select(tree, pairs, seed=42):
    groups = {}
    for item in tree:
        p = Path(item['path'])
        if item['type'] != 'blob' or p.suffix.lower() != '.mp4':
            continue
        if len(p.parts) != 4 or p.parts[0] != PREFIX or p.parts[1] not in (
                'violent', 'non-violent') or p.parts[2] not in ('cam1', 'cam2'):
            raise ValueError(f'Unexpected source path: {p}')
        if not 0 < item['size'] < 100 * 1024**2:
            raise ValueError('Unexpected source file size')
        key = (p.parts[1], p.stem)
        groups.setdefault(key, []).append(item)
    if not groups or any(len(v) != 2 or {Path(i['path']).parts[2] for i in v}
                         != {'cam1', 'cam2'} for v in groups.values()):
        raise ValueError('Missing or duplicate paired camera views')
    rng = random.Random(seed)
    chosen = []
    for label in ('violent', 'non-violent'):
        keys = sorted(k for k in groups if k[0] == label)
        if len(keys) < 3 or (pairs is not None and not 3 <= pairs <= len(keys)):
            raise ValueError('Not enough paired actions for requested split')
        rng.shuffle(keys)
        for k in keys if pairs is None else keys[:pairs]:
            chosen.extend(groups[k])
    return sorted(chosen, key=lambda x: x['path'])


def verify(path, item):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != item['size']:
        return False
    h = hashlib.sha1(f"blob {item['size']}\0".encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest() == item['sha']


def storage(root, uuid, required):
    repo = Path(__file__).resolve().parents[2]
    root = root.expanduser().resolve()
    if root == repo or root.is_relative_to(repo) or root == Path('/'):
        raise ValueError('Choose a dedicated data directory outside the repo')
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    actual = subprocess.check_output(
        ['findmnt', '-n', '-o', 'UUID', '-T', str(ancestor)], text=True).strip()
    if not uuid or actual != uuid:
        raise ValueError('Storage filesystem UUID does not match the explicit target')
    if shutil.disk_usage(ancestor).free < required + RESERVE:
        raise ValueError('Insufficient free space with 4 GiB reserved')
    return root


def download_file(root, target, url, size, validate):
    if not target.resolve().is_relative_to(root):
        raise ValueError('Destination escapes storage root')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not validate(target):
            raise ValueError(f'Existing file failed verification: {target}')
        return
    if shutil.disk_usage(root).free < size + RESERVE:
        raise ValueError('Free-space reserve reached')
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
            temp = Path(f.name)
            with request(url) as response:
                remaining = size
                while remaining:
                    chunk = response.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
                if remaining or response.read(1):
                    raise ValueError('Unexpected source length')
        if not validate(temp):
            raise ValueError(f'Upstream checksum verification failed: {target.name}')
        if target.exists() or target.is_symlink():
            raise ValueError('Destination appeared during download')
        temp.rename(target)
        print('Verified', target.relative_to(root), flush=True)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def acquire(root, items):
    for item in items:
        target = root / 'raw' / 'airtlab' / item['path']
        url = f'https://raw.githubusercontent.com/{REPO}/{REVISION}/{item["path"]}'
        download_file(root, target, url, item['size'], lambda p: verify(p, item))


def verify_encoder(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != ENCODER_SIZE:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == ENCODER_SHA256


def acquire_encoder(root):
    download_file(root, root / 'weights' / ENCODER_NAME, ENCODER_URL,
                  ENCODER_SIZE, verify_encoder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--filesystem-uuid')
    p.add_argument('--download', action='store_true')
    p.add_argument('--accept-research-terms', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--pairs-per-class', type=int, default=8)
    group.add_argument('--all', action='store_true')
    a = p.parse_args()
    with request(f'https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1') as response:
        tree = json.load(response)
    if tree.get('truncated') or sum(x['path'].endswith('.mp4') for x in tree['tree']) != 350:
        raise ValueError('Pinned dataset tree is incomplete')
    items = select(tree['tree'], None if a.all else a.pairs_per_class)
    total = sum(x['size'] for x in items)
    print(json.dumps({'revision': REVISION, 'clips': len(items), 'bytes': total,
                      'encoder_bytes': ENCODER_SIZE, 'mode': 'download' if a.download else 'plan'}, indent=2), flush=True)
    if not a.download:
        return
    if not a.accept_research_terms:
        p.error('Review upstream research/education terms before acquisition')
    root = storage(a.root, a.filesystem_uuid, total + ENCODER_SIZE)
    for folder in ('raw','processed','annotations','manifests','weights','training-runs'):
        (root / folder).mkdir(parents=True, exist_ok=True)
    acquire(root, items)
    acquire_encoder(root)
    receipt = root / 'manifests' / f'airtlab-{len(items)}-clips.json'
    if not receipt.exists():
        receipt.write_text(json.dumps({'revision': REVISION, 'files': items, 'encoder': {'name': ENCODER_NAME, 'sha256': ENCODER_SHA256, 'url': ENCODER_URL}}, indent=2)+'\n')
    print('All selected media verified; receipt:', receipt)


if __name__ == '__main__':
    main()
