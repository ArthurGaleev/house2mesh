"""Prepare a private Kaggle weight dataset from verified local checkpoints; never upload."""
import argparse
import json
import os
from pathlib import Path
import shutil

from scripts.setup_vidmap_omega import (ROOT, SOURCE, PINS, WEIGHTS_MANIFEST, WEIGHTS_SCHEMA,
                                digest, pins_digest, weight_paths, verify_weights_bundle)


def prepare(out, dataset):
    if out.exists():
        raise ValueError("Use a fresh weight dataset directory")
    out.mkdir(parents=True)
    manifest = {"schema": WEIGHTS_SCHEMA, "pins_sha256": pins_digest(PINS), "files": {}}
    for key, source in weight_paths().items():
        actual = digest(source)
        if actual not in {PINS[key]["sha256"], PINS[key].get("original_file_sha256")}:
            raise ValueError("Local checkpoint differs from pins: " + key)
        destination = out / source.name
        # Uploads only read these files. Hard links avoid duplicating 5.3 GiB locally.
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)
        manifest["files"][key] = {"filename": source.name, "sha256": actual, "bytes": source.stat().st_size}
    (out / WEIGHTS_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(ROOT / "runtime/vidmap/omega.json", out / "omega-pins.json")
    shutil.copyfile(SOURCE / "third_party/vggtomega/LICENSE", out / "VGGT-LICENSE.txt")
    (out / "ASSET-NOTICES.txt").write_text(
        "Private cache of unmodified upstream checkpoints for House2Mesh.\n"
        "No new rights or common licence are granted for this bundle.\n"
        "VGGT-Omega retains the FAIR Noncommercial Research License; see VGGT-LICENSE.txt.\n"
        "RoMa-Omega declares its code MIT; a separate matcher checkpoint licence has not been verified.\n"
        "VGG19-BN retains its upstream model terms: https://pytorch.org/vision/stable/models.html\n"
        "Upstream URLs, revisions and accepted checksums are recorded in omega-pins.json.\n"
        "The manifest identifies the exact original serialization included, with no precision conversion.\n")
    (out / "dataset-metadata.json").write_text(json.dumps({
        "id": dataset, "title": "House2Mesh Omega Weights", "isPrivate": True,
        "licenses": [{"name": "other"}],
        "description": "Private cache of the three unchanged RoMa-Omega inference checkpoints. "
                       "See ASSET-NOTICES.txt, VGGT-LICENSE.txt and omega-pins.json for separate upstream terms "
                       "and provenance. No private photos, credentials, environments or experiment results."
    }, indent=2) + "\n")
    verify_weights_bundle(out)
    print(json.dumps({"dataset": dataset, "bytes": sum(x["bytes"] for x in manifest["files"].values()),
                      "manifest_sha256": digest(out / WEIGHTS_MANIFEST)}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dataset", required=True, help="owner/private-dataset-slug")
    args = cli.parse_args()
    prepare(args.out, args.dataset)
