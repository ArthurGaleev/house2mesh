"""Freeze a portable matching job from a checked Keystone control; never alter it."""
import argparse
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
from PIL import Image

from house2mesh.inputs import sha256, write_json, json_digest


def prepare(control, out):
    control, out = control.resolve(), out.resolve()
    if out.exists():
        raise ValueError("Use a fresh job directory")
    report = json.loads((control / "run.json").read_text())
    if report["status"] != "completed" or report["config"]["matcher"] != "LoMaB":
        raise ValueError("Require the completed LoMa-B control")
    pairs = json.loads((control / "keystone/pairs.json").read_text())
    out.mkdir(parents=True)
    images, features = [], {}
    with h5py.File(control / "keystone/house_matches.h5") as file:
        group = file["scenes/scene"]
        if not group.attrs.get("complete"):
            raise ValueError("Control matching is incomplete")
        names = list(group["image_names"].asstr()[:])
        sizes = group["original_image_sizes"][:]
        for i, (name, size) in enumerate(zip(names, sizes)):
            rel = Path("images") / name
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unsafe image path")
            source = control / "inputs" / name
            digest = sha256(source)
            if digest != report["input_artifacts_sha256"]["inputs/" + name]:
                raise ValueError("Prepared image changed")
            with Image.open(source) as im:
                if (im.height, im.width) != tuple(size):
                    raise ValueError("Image dimensions changed")
            destination = out / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            features[str(i)] = group[f"features/{i}/feats"][:]
            if features[str(i)].shape != (4096, 2) or not np.isfinite(features[str(i)]).all():
                raise ValueError("Invalid fixed observations")
            images.append({"name": name, "path": str(rel), "size_hw": list(map(int, size)), "sha256": digest})
    if len(set(map(tuple, pairs))) != len(pairs) or any(not 0 <= i < j < len(images) for i, j in pairs):
        raise ValueError("Invalid pair graph")
    np.savez_compressed(out / "observations.npz", **features)
    rng = np.random.default_rng(20261207)
    selected = set()
    categories = {}
    def choose(label, candidates, count):
        candidates = sorted(set(candidates) - selected)
        indices = rng.choice(len(candidates), min(count, len(candidates)), replace=False)
        chosen = [candidates[i] for i in indices]
        selected.update(chosen)
        categories[label] = chosen
    pair_lookup = {tuple(pair): i for i, pair in enumerate(pairs)}
    integration_images = list(range(0, 36, 3))
    integration = [pair_lookup[a, b] for n, a in enumerate(integration_images) for b in integration_images[n+1:] if (a,b) in pair_lookup]
    selected.update(integration)
    categories["integration"] = integration
    choose("adjacent", [k for k,(i,j) in enumerate(pairs) if j-i == 1], 250)
    choose("temporal", [k for k,(i,j) in enumerate(pairs) if 1 < j-i < 60], 250)
    choose("retrieval", [k for k,(i,j) in enumerate(pairs) if j-i >= 60], 334)
    with h5py.File(control / "keystone/house_matches.h5") as file:
        counts = [(len(file[f"scenes/scene/matches/{i}_{j}/matches"]), k) for k,(i,j) in enumerate(pairs)]
    choose("weak_control_links", [k for count,k in sorted(counts) if count < 50], 1000-len(selected))
    choose("fill", range(len(pairs)), 1000-len(selected))
    reference = sorted(set(integration + [k for key, values in categories.items() if key != "integration" for k in values[:4]]))
    job = {"schema": "omega-fixed-observations-v1", "images": images, "pairs": pairs,
           "observations_sha256": sha256(out / "observations.npz"),
           "input_sequence_sha256": report["input_sequence_sha256"], "input_content_sha256": report["input_content_sha256"],
           "detector": {"name": "DaD", "count": 4096, "control_matcher": "LoMaB", "source_commit": report["source_commit"],
                        "control_matches_sha256": sha256(control / "keystone/house_matches.h5"), "sources": report["sources"]},
           "matching": {"setting": "precise", "resolutions": [800,1280], "bidirectional": True,
                        "sparse_rule": "upstream forward match_keypoints", "max_dist": .005, "cert_th": .05},
           "pilot": sorted(selected), "reference": reference, "integration_images": integration_images,
           "pilot_categories": categories}
    write_json(out / "job.json", job)
    write_json(out / "identity.json", {"job_sha256": json_digest(job)})
    print(f"Frozen {len(images)} images, {len(pairs)} pairs, {len(selected)} pilot / {len(reference)} reference pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.control, args.out)
