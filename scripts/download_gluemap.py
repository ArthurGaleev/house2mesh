"""Download and verify pinned public GLUEMAP checkpoints without credentials."""
import argparse
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen

from house2mesh.inputs import sha256

from house2mesh.assets import model_path, asset_path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify-only', action='store_true')
    cli.add_argument('--model', choices=['pi3', 'pi3x', 'vggt_omega'], default='pi3')
    args = cli.parse_args()
    args.verify_only = args.verify_only or os.environ.get('HOUSE2MESH_WEIGHTS_OFFLINE') == '1'
    entries = json.loads((ROOT / 'runtime/gluemap/weights.json').read_text())
    dest = model_path('gluemap')
    dest.mkdir(parents=True, exist_ok=True)
    for name, entry in entries.items():
        if name in ('pi3', 'pi3x', 'vggt_omega') and name != args.model:
            continue
        path = dest / entry['destination']
        if not path.exists():
            if args.verify_only:
                raise FileNotFoundError(path)
            print('Downloading', name, flush=True)
            if 'repo_id' in entry:
                from huggingface_hub import hf_hub_download
                source = Path(hf_hub_download(entry['repo_id'], entry['filename'],
                              revision=entry['revision'], token=False))
                if sha256(source) != entry['sha256']:
                    raise ValueError('Downloaded checkpoint hash differs: ' + name)
                os.link(source, path)
            else:
                existing = asset_path(entry['cache_path']) if 'cache_path' in entry else model_path('da3-streaming') / entry['destination']
                if existing.is_file() and sha256(existing) == entry['sha256']:
                    os.link(existing, path)
                else:
                    pending = path.with_suffix(path.suffix + '.partial')
                    with urlopen(entry['url']) as response, pending.open('wb') as stream:
                        shutil.copyfileobj(response, stream)
                    if sha256(pending) != entry['sha256']:
                        raise ValueError('Downloaded checkpoint hash differs: ' + name)
                    pending.rename(path)
        if path.stat().st_size != entry['size'] or sha256(path) != entry['sha256']:
            raise ValueError('Checkpoint identity differs: ' + name)
        if 'cache_path' in entry:
            cache = asset_path(entry['cache_path'])
            cache.parent.mkdir(parents=True, exist_ok=True)
            if not cache.exists():
                os.link(path, cache)
            if sha256(cache) != entry['sha256']:
                raise ValueError('Torch checkpoint cache differs: ' + name)
        print('Verified', name, entry['sha256'][:12], flush=True)


if __name__ == '__main__':
    main()
