import json, os

manifest_dir = 'datasets/manifests'
errors = []
for fname in sorted(os.listdir(manifest_dir)):
    if fname.endswith('.json') and fname != 'README.md' and fname != 'dataset_registry.json':
        fpath = os.path.join(manifest_dir, fname)
        try:
            with open(fpath) as f:
                data = json.load(f)
        except Exception as e:
            errors.append((fname, str(e)))

print(f'Manifest parse errors ({len(errors)}):')
for fname, err in errors:
    print(f'  {fname}: {err}')