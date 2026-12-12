"""Install optional pinned RoMa-Omega source and public PyTorch checkpoints.

Run after setup_vidmap.sh. No credentials, hosted inference, or MLX runtime needed.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request

from house2mesh.assets import model_path, asset_path

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "runtime/vidmap/omega.json").read_text())
SOURCE = ROOT / "vendor/romaomega"
ASSETS = model_path("romaomega")
WEIGHTS_MANIFEST = "omega-weights-manifest.json"
WEIGHTS_SCHEMA = "house2mesh-omega-weights-v1"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA256 for {path}: {actual}")


def pins_digest(pins):
    return hashlib.sha256(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def weight_paths(root=ROOT, pins=PINS):
    return {
        "matcher": asset_path("models/romaomega/romaomega.pth", root),
        "backbone": asset_path("models/romaomega", root) / pins["backbone"]["filename"],
        "vgg19bn_initialization": asset_path(".cache/torch/hub/checkpoints/vgg19_bn-c79401a0.pth", root),
    }


def verify_weights_bundle(directory, pins=PINS):
    """Verify every attached checkpoint before creating links or contacting upstream."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / WEIGHTS_MANIFEST).read_text())
    if manifest.get("schema") != WEIGHTS_SCHEMA or manifest.get("pins_sha256") != pins_digest(pins):
        raise ValueError("Weight bundle source pins differ")
    paths = weight_paths(pins=pins)
    if set(manifest.get("files", {})) != set(paths):
        raise ValueError("Weight bundle must contain exactly the three required checkpoints")
    for key, destination in paths.items():
        entry = manifest["files"][key]
        if entry["filename"] != destination.name:
            raise ValueError("Unexpected checkpoint filename: " + key)
        source = directory / entry["filename"]
        allowed = {pins[key]["sha256"], pins[key].get("original_file_sha256")}
        if entry["sha256"] not in allowed or not source.is_file() or source.stat().st_size != entry["bytes"]:
            raise ValueError("Missing or unexpected attached checkpoint: " + key)
        verify(source, entry["sha256"])
        print("Verified attached checkpoint: " + source.name, flush=True)
    return manifest


def use_local_weights(directory, root=ROOT, pins=PINS):
    """Link verified read-only Kaggle inputs into the existing loader's cache paths."""
    directory = Path(directory).resolve()
    manifest = verify_weights_bundle(directory, pins)
    for key, destination in weight_paths(root, pins).items():
        source = directory / manifest["files"][key]["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            verify(destination, manifest["files"][key]["sha256"])
        elif destination.is_symlink():
            raise ValueError("Broken checkpoint link: " + str(destination))
        else:
            destination.symlink_to(source)
    return {"mode": "attached-private-dataset", "manifest_sha256": digest(directory / WEIGHTS_MANIFEST),
            "files": manifest["files"], "external_weight_downloads": False}


def download(url, path, checksum):
    if path.exists():
        verify(path, checksum)
        return
    if os.environ.get("HOUSE2MESH_WEIGHTS_OFFLINE") == "1":
        raise FileNotFoundError("Preload pinned Omega weight: " + str(path))
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading public asset {path.name}", flush=True)
    urllib.request.urlretrieve(url, temporary)
    verify(temporary, checksum)
    temporary.replace(path)


def prepare_source():
    if not SOURCE.exists():
        subprocess.run(["git", "clone", PINS["source"]["url"], str(SOURCE)], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "--detach", PINS["source"]["revision"]], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "submodule", "update", "--init", "--recursive"], check=True)
    for path, revision in ((SOURCE, PINS["source"]["revision"]),
                           (SOURCE / "third_party/vggtomega", PINS["vggt_source_revision"])):
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError(f"Unexpected source revision at {path}: {actual}")
    # Upstream infers a process-global device; make our explicit backend win
    # before the other inference modules import that value. No model math changes.
    path = SOURCE / "src/romaomega/device.py"
    original = subprocess.check_output(["git", "-C", str(SOURCE), "show", "HEAD:src/romaomega/device.py"], text=True)
    addition = '\n# House2Mesh explicit backend (checked source patch).\nimport os\nif "HOUSE2MESH_OMEGA_DEVICE" in os.environ:\n    device = torch.device(os.environ["HOUSE2MESH_OMEGA_DEVICE"])\n'
    if path.read_text() not in (original, original + addition):
        raise ValueError("Unexpected RoMa-Omega device patch")
    path.write_text(original + addition)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sources = cli.add_mutually_exclusive_group()
    sources.add_argument("--official-backbone", type=Path,
                     help="Copy an already downloaded official vggt_omega_1b_512.pt; leave the source unchanged")
    sources.add_argument("--weights-dir", type=Path,
                         help="Require all pinned checkpoints from this bundle; never download fallback weights")
    cli.add_argument("--weights-report", type=Path, help="Save the verified attached-weight identity")
    args = cli.parse_args()
    if args.weights_report and not args.weights_dir:
        cli.error("--weights-report requires --weights-dir")
    if args.weights_dir:
        report = use_local_weights(args.weights_dir)
        if args.weights_report:
            args.weights_report.parent.mkdir(parents=True, exist_ok=True)
            args.weights_report.write_text(json.dumps(report, indent=2) + "\n")
    prepare_source()
    ASSETS.mkdir(parents=True, exist_ok=True)
    if args.weights_dir:
        shutil.copyfile(SOURCE / "third_party/vggtomega/LICENSE", ASSETS / "VGGT-LICENSE.txt")
        print("Pinned full RoMa-Omega assets ready from attached files; no weight downloads", flush=True)
        return
    backbone = ASSETS / PINS["backbone"]["filename"]
    if args.official_backbone is not None:
        verify(args.official_backbone, PINS["backbone"]["original_file_sha256"])
        if args.official_backbone.resolve() != backbone.resolve():
            pending = backbone.with_suffix(".official.tmp")
            shutil.copyfile(args.official_backbone, pending)
            verify(pending, PINS["backbone"]["original_file_sha256"])
            pending.replace(backbone)
    for entry, path in (
        (PINS["matcher"], ASSETS / "romaomega.pth"),
        (PINS["backbone"], ASSETS / PINS["backbone"]["filename"]),
        (PINS["vgg19bn_initialization"], asset_path(".cache/torch/hub/checkpoints/vgg19_bn-c79401a0.pth")),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path == backbone and path.exists():
            actual = digest(path)
            if actual not in (entry["sha256"], entry["original_file_sha256"]):
                raise ValueError("Unrecognized backbone checkpoint: " + actual)
            print("Backbone: " + ("official" if actual == entry["original_file_sha256"] else "mirror"), flush=True)
        else:
            download(entry["url"], path, entry["sha256"])
    # Preserve the backbone's licence next to the downloaded assets.
    shutil.copyfile(SOURCE / "third_party/vggtomega/LICENSE", ASSETS / "VGGT-LICENSE.txt")
    print("Pinned full RoMa-Omega assets verified", flush=True)


if __name__ == "__main__":
    main()
