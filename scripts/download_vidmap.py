"""Fetch public, pinned VidMap weights into project-local caches."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

from house2mesh.assets import model_path, asset_path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    hub = asset_path(".cache/torch/hub")
    weights = json.loads((ROOT / "runtime/vidmap/weights.json").read_text())["weights"]
    for filename, url, expected in weights:
        dest = hub / filename
        if not dest.exists():
            if os.environ.get("HOUSE2MESH_WEIGHTS_OFFLINE") == "1":
                raise FileNotFoundError("Preload pinned weight: " + str(dest))
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_suffix(".download")
            print("Downloading", filename, flush=True)
            with urlopen(url, timeout=120) as source, pending.open("wb") as target:
                shutil.copyfileobj(source, target)
            if digest(pending) != expected:
                raise ValueError(f"Weight checksum mismatch: {filename}")
            os.replace(pending, dest)
        if digest(dest) != expected:
            raise ValueError(f"Weight checksum mismatch: {filename}")
        print("Verified", filename, flush=True)
    snapshots = json.loads((ROOT / "runtime/vidmap/weights.json").read_text())["snapshots"]
    for repository, revision, files in snapshots:
        for filename, expected in files.items():
            # Reuse an identical public weight already downloaded by the control.
            dest = asset_path(".cache/huggingface/hub") / ("models--" + repository.replace("/", "--")) / "snapshots" / revision / filename
            old = model_path("da3-streaming") / filename
            if repository.startswith("depth-anything/") and not dest.exists() and old.exists() and digest(old) == expected:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(old)
            path = dest if dest.is_file() else Path(hf_hub_download(repository, filename, revision=revision,
                local_files_only=os.environ.get("HOUSE2MESH_WEIGHTS_OFFLINE") == "1", token=False))
            if digest(path) != expected:
                raise ValueError(f"Weight checksum mismatch: {repository}/{filename}")
            print("Verified", repository, filename, flush=True)


if __name__ == "__main__":
    main()
