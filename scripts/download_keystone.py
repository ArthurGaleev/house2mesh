"""Download public checkpoints; verify every byte against the recorded first-use identity."""
import argparse
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen

from huggingface_hub import hf_hub_download
from house2mesh.inputs import sha256

from house2mesh.assets import asset_path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    args.verify_only = args.verify_only or os.environ.get("HOUSE2MESH_WEIGHTS_OFFLINE") == "1"
    for weight in json.loads((ROOT / "runtime/keystone/weights.json").read_text()):
        path = asset_path(".cache/torch/hub/checkpoints") / weight["filename"]
        if not path.exists() and not args.verify_only:
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".download")
            print("Downloading", weight["filename"], flush=True)
            with urlopen(weight["url"], timeout=120) as source, pending.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if sha256(pending) != weight["sha256"]:
                raise ValueError("Downloaded checkpoint checksum mismatch")
            os.replace(pending, path)
        if not path.is_file() or sha256(path) != weight["sha256"]:
            raise ValueError(f"Missing or changed checkpoint: {weight['filename']}")
        print("Verified", weight["filename"], flush=True)
    weight = json.loads((ROOT / "runtime/keystone/sources.json").read_text())["megaloc_weights"]
    path = Path(hf_hub_download(weight["repo"], weight["filename"], revision=weight["revision"],
                               local_files_only=args.verify_only, token=False))
    if sha256(path) != weight["sha256"]:
        raise ValueError("MegaLoc checkpoint checksum mismatch")
    print("Verified pinned MegaLoc", flush=True)


if __name__ == "__main__":
    main()
