"""List/check pinned public model files. Never download, copy or change them."""
import argparse
import json
from pathlib import Path
from urllib.parse import quote

from .assets import asset_path
from .workflow import file_hash

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def asset_catalog(root=ROOT, model='vggt_omega'):
    """Only public checkpoint paths, never the surrounding credential/cache tree."""
    specs = {}
    def hf(repo, revision, name):
        return 'https://huggingface.co/' + repo + '/resolve/' + revision + '/' + quote(name)
    def add(path, hashes, url, label):
        hashes = [hashes] if isinstance(hashes, str) else hashes
        if path in specs and set(specs[path]['sha256']).isdisjoint(hashes):
            raise ValueError('Conflicting weight pins: ' + path)
        accepted = sorted(set(specs.get(path, {'sha256': hashes})['sha256']) & set(hashes))
        specs[path] = {'sha256': accepted, 'url': url, 'model': label}
    da3 = read(root / 'runtime/da3/sources.json')
    for name, sha in da3['da3_weights']['files_sha256'].items():
        add('models/da3-streaming/' + name, sha,
            hf(da3['da3_weights']['repository'], da3['da3_weights']['revision'], name), 'DA3 Nested Giant Large')
    add('models/da3-streaming/dino_salad.ckpt', da3['salad_weights']['sha256'], da3['salad_weights']['url'], 'SALAD')
    vidmap = read(root / 'runtime/vidmap/weights.json')
    for name, url, sha in vidmap['weights']:
        add('.cache/torch/hub/' + name, sha, url, name)
    snapshots = list(vidmap['snapshots'])
    key = read(root / 'runtime/keystone/sources.json')['megaloc_weights']
    snapshots.append((key['repo'], key['revision'], {key['filename']: key['sha256']}))
    for repo, revision, files in snapshots:
        for name, sha in files.items():
            add('.cache/huggingface/hub/models--' + repo.replace('/', '--') + '/snapshots/' + revision + '/' + name,
                sha, hf(repo, revision, name), repo)
    for row in read(root / 'runtime/keystone/weights.json'):
        add('.cache/torch/hub/checkpoints/' + row['filename'], row['sha256'], row['url'], row['filename'])
    omega = read(root / 'runtime/vidmap/omega.json')
    add('models/romaomega/romaomega.pth', omega['matcher']['sha256'], omega['matcher']['url'], 'RoMa-Omega')
    add('models/romaomega/' + omega['backbone']['filename'],
        [omega['backbone']['sha256'], omega['backbone']['original_file_sha256']], omega['backbone']['url'], 'VGGT-Omega backbone')
    add('.cache/torch/hub/checkpoints/vgg19_bn-c79401a0.pth', omega['vgg19bn_initialization']['sha256'],
        omega['vgg19bn_initialization']['url'], 'VGG19 BN')
    if model != 'none':
        for name, row in read(root / 'runtime/gluemap/weights.json').items():
            if name in ('pi3', 'pi3x', 'vggt_omega') and name != model:
                continue
            url = row.get('url') or hf(row['repo_id'], row['revision'], row['filename'])
            add('models/gluemap/' + row['destination'], row['sha256'], url, 'GLUEMAP ' + name)
            if 'cache_path' in row:
                add(row['cache_path'], row['sha256'], url, 'GLUEMAP ' + name)
    return specs


def asset_specs(root=ROOT, model='vggt_omega'):
    return {name: row['sha256'] for name, row in asset_catalog(root, model).items()}


def check_assets(root=ROOT, model='vggt_omega'):
    problems = []
    verified = {}
    catalog = asset_catalog(root, model)
    for name, row in catalog.items():
        path = asset_path(name, root)
        instruction = (f"{row['model']}\n  Expected: {path}\n  Download: {row['url']}\n"
                       f"  SHA-256: {' or '.join(row['sha256'])}")
        if not path.is_file():
            problems.append('Missing ' + instruction)
            continue
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        sha = verified.setdefault(key, None)
        if sha is None:
            sha = verified[key] = file_hash(path)
        if sha not in row['sha256']:
            problems.append('Wrong SHA-256 for ' + instruction)
    if problems:
        raise ValueError('\n'.join(problems))
    return {'checked_paths': len(catalog), 'distinct_files': len(verified), 'passed': True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=['none', 'pi3', 'pi3x', 'vggt_omega'], default='none')
    cli.add_argument('--list', action='store_true', help='List model names, paths, pinned URLs and hashes without checking files')
    args = cli.parse_args()
    result = ({'weights': [{**row, 'path': str(asset_path(name))} for name, row in asset_catalog(model=args.model).items()]}
              if args.list else check_assets(model=args.model))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
