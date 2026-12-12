"""Copy a consecutive subset for an explicit server smoke test; originals stay untouched."""
import argparse
import json
from pathlib import Path
import shutil

from house2mesh.inputs import inventory, unique_rows, sha256, write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--photos', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--start', type=int, default=0)
    cli.add_argument('--count', type=int, default=24)
    args = cli.parse_args()
    source, out = args.photos.resolve(), args.out.resolve()
    if out.exists() or out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Choose a new subset directory outside the originals')
    data = inventory(source)
    selected = unique_rows(data)[args.start:args.start + args.count]
    if args.start < 0 or args.count < 5 or len(selected) != args.count:
        raise ValueError('Choose at least five available consecutive unique images')
    out.mkdir(parents=True)
    for row in selected:
        path = out / row['name']; path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / row['name'], path)
        if sha256(path) != row['sha256']:
            raise ValueError('Photo changed during subset creation')
    write_json(out / 'subset.json', {'source_sequence_sha256': data['sequence_sha256'],
        'start': args.start, 'count': args.count, 'photos': selected, 'purpose': 'Runtime smoke test, not quality evidence'})
    print(json.dumps({'photos': str(out), 'count': len(selected)}))


if __name__ == '__main__':
    main()
