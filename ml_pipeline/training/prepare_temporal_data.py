"""CPU-only indexing and data quality checks for approved local temporal datasets.

No network, model loading, training or deployment. Use ffprobe only when explicitly
requested. Metadata stays in the designated training workspace, not production Pi.
"""
import argparse
import csv
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ('path', 'label', 'source_id', 'group_id', 'split', 'sha256', 'rights')
SPLITS = ('train', 'val', 'test')
LABELS = {
    'human': {'violent_action', 'ordinary_activity'},
    'dog': {'potentially_aggressive_behavior', 'ordinary_behavior'},
}


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def local_file(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'Expected a relative media path: {relative!r}')
    target = (root / p).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise ValueError(f'Missing or out-of-root media file: {relative!r}')
    return target


def index_airtlab(root, seed=42):
    """Group the two views of each staged action before allocating splits.

    Source release agreement permits research and educational use. This index is
    for that scope only. It does not establish participant-independent splits.
    """
    root = Path(root).resolve()
    groups = defaultdict(list)
    for folder, label in [('violent', 'violent_action'), ('non-violent', 'ordinary_activity')]:
        for cam in ('cam1', 'cam2'):
            for clip in sorted((root / folder / cam).glob('*.mp4')):
                relative = clip.relative_to(root).as_posix()
                groups[(label, clip.stem)].append((cam, relative))
    if not groups:
        raise ValueError('No AIRTlab clips found; point at the violence-detection-dataset directory')
    rng = random.Random(seed)
    rows = []
    for label in sorted(LABELS['human']):
        keys = sorted(key for key in groups if key[0] == label)
        if len(keys) < 3:
            raise ValueError(f'Need at least 3 paired source actions per label: {label}')
        rng.shuffle(keys)
        n_val, n_test = max(1, round(len(keys) * .15)), max(1, round(len(keys) * .15))
        for i, key in enumerate(keys):
            views = groups[key]
            if sorted(view for view, _ in views) != ['cam1', 'cam2']:
                raise ValueError(f'Expected both camera views for {key}')
            split = 'val' if i < n_val else 'test' if i < n_val+n_test else 'train'
            for _, relative in sorted(views):
                rows.append({'path':relative, 'label':label, 'source_id':'airtlab_2020',
                             'group_id':f'airtlab_2020:{label}:{key[1]}', 'split':split,
                             'sha256':digest(local_file(root, relative)), 'rights':'research_education'})
    return rows


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                             '-show_entries', 'stream=codec_name,width,height:format=duration',
                             '-of', 'json', str(path)], capture_output=True, text=True,
                            timeout=30, check=True)
    data = json.loads(result.stdout)
    streams = data.get('streams', [])
    duration = float(data.get('format', {}).get('duration', 0))
    if not streams or duration <= 0 or min(streams[0].get('width', 0), streams[0].get('height', 0)) <= 0:
        raise ValueError(f'No usable video stream: {path.name}')
    return duration


def audit(root, rows, task, verify_video=False, owner_authorization=None):
    root = Path(root).resolve()
    counts, group_splits, hash_splits, paths = Counter(), {}, {}, set()
    total_duration = 0.0
    for row in rows:
        if any(not row.get(key) for key in FIELDS):
            raise ValueError('Missing required index column or value')
        if row['label'] not in LABELS[task] or row['split'] not in SPLITS:
            raise ValueError('Unexpected label or split')
        if row['rights'] not in {'research_education', 'approved_for_training', 'research_noncommercial'}:
            raise ValueError('Training permission must be reviewed before indexing')
        media = local_file(root, row['path'])
        if media in paths:
            raise ValueError(f'Duplicate media path: {row["path"]}')
        paths.add(media)
        actual = digest(media)
        if actual != row['sha256']:
            raise ValueError(f'Checksum mismatch: {row["path"]}')
        group = (row['source_id'], row['group_id'])
        for key, table in [(group, group_splits), (actual, hash_splits)]:
            if key in table and table[key] != row['split']:
                raise ValueError(f'Cross-split leakage: {row["path"]}')
            table[key] = row['split']
        counts[(row['split'], row['label'])] += 1
        if verify_video:
            total_duration += probe(media)
    missing = [(s,l) for s in SPLITS for l in sorted(LABELS[task]) if not counts[(s,l)]]
    if missing:
        raise ValueError(f'Missing split/label combinations: {missing}')
    auth = owner_authorization if isinstance(owner_authorization, dict) else {}
    sources = {r['source_id'] for r in rows}
    covered = set(auth.get('authorized_source_ids', []))
    manifest_authorized = bool(auth.get('authorized_by') == 'owner' and auth.get('training_authorized') is True and isinstance(auth.get('authorized_at'), str) and auth.get('authorized_at').strip() and sources and sources.issubset(covered) and auth.get('commercial_use_authorized') is False)
    training_authorized = manifest_authorized
    return {'task':task, 'clip_count':len(paths), 'source_groups':len(group_splits),
            'split_counts':{s:{l:counts[(s,l)] for l in sorted(LABELS[task])} for s in SPLITS},
            'video_metadata_checked':verify_video, 'video_duration_seconds':round(total_duration, 2) if verify_video else None,
            'training_authorized':bool(training_authorized), 'authorization_by':'owner' if training_authorized else None, 'authorization_scope':auth.get('scope') if training_authorized else None, 'commercial_use_authorized':False, 'note':'Metadata checks do not establish label correctness, consent, subject independence or model readiness.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    build = subparsers.add_parser('index-airtlab')
    build.add_argument('--root', type=Path, required=True)
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--seed', type=int, default=42)
    check = subparsers.add_parser('audit')
    check.add_argument('--root', type=Path, required=True)
    check.add_argument('--index', type=Path, required=True)
    check.add_argument('--task', choices=tuple(LABELS), required=True)
    check.add_argument('--ffprobe', action='store_true')
    args = parser.parse_args()
    if args.command == 'index-airtlab':
        rows = index_airtlab(args.root, args.seed)
        report = audit(args.root, rows, 'human')
        # Do not silently overwrite a reviewed split file.
        with args.output.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        with args.index.open(encoding='utf-8', newline='') as stream:
            report = audit(args.root, list(csv.DictReader(stream)), args.task, args.ffprobe)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
