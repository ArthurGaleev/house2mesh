"""Fetch LoMa-R's public checkpoint and verify its official release digest."""
import argparse
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen

from house2mesh.inputs import sha256

from house2mesh.assets import asset_path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    args.verify_only = args.verify_only or os.environ.get('HOUSE2MESH_WEIGHTS_OFFLINE') == '1'
    pin = json.loads((ROOT / "runtime/keystone/loma-r.json").read_text())
    path = asset_path(".cache/torch/hub/checkpoints") / pin["filename"]
    if not path.exists() and not args.verify_only:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".download")
        print("Downloading", pin["filename"], flush=True)
        with urlopen(pin["url"], timeout=120) as source, pending.open("wb") as dest:
            shutil.copyfileobj(source, dest)
        if pending.stat().st_size != pin["size_bytes"] or sha256(pending) != pin["sha256"]:
            raise ValueError("LoMa-R checkpoint differs from the official release digest")
        os.replace(pending, path)
    if not path.is_file() or sha256(path) != pin["sha256"]:
        raise ValueError("Missing or changed LoMa-R checkpoint")
    print("Verified LoMa-R", pin["sha256"], flush=True)


if __name__ == "__main__":
    main()
