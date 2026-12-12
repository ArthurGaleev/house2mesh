"""Reuse only verified native MegaLoc descriptors/pairs across LoMa variants."""
import json
import shutil

import h5py
import numpy as np
from keystone.chunking import make_chunks, chunk_pairs

from .inputs import sha256, write_json
from .keystone_cache import check_reuse_identity


def check_retrieval_identity(old, report):
    # Apply the existing strict matching provenance guard, permitting only the
    # explicitly irrelevant matcher and export reference differences. Images,
    # initializer, native pairing code, dependencies and device still must agree.
    from copy import deepcopy
    candidate = deepcopy(report)
    candidate["config"]["matcher"] = old["config"]["matcher"]
    candidate["input_artifacts_sha256"].pop("meshing_reference.json", None)
    previous = deepcopy(old)
    previous["input_artifacts_sha256"].pop("meshing_reference.json", None)
    check_reuse_identity(previous, candidate)


def check_retrieval_file(path, names, pairs, config):
    with h5py.File(path, "r") as file:
        group = file["scenes/scene"]
        if not group.attrs.get("complete", False) or list(group["image_names"].asstr()[:]) != names:
            raise ValueError("Retrieval cache is incomplete or has a different image order")
        descriptors = group["descriptors"][:].astype(np.float32)
    if descriptors.shape != (len(names), 8448) or not np.isfinite(descriptors).all():
        raise ValueError("Invalid MegaLoc descriptors")
    norms = np.linalg.norm(descriptors, axis=1)
    if not np.allclose(norms, 1., atol=.002):
        raise ValueError("MegaLoc descriptors are not normalized")
    chunks = make_chunks(config["layout"], names, config["chunk_size"], descriptors)
    regenerated = [list(p) for p in chunk_pairs(chunks, descriptors, config["retrieval_neighbors"])]
    if regenerated != pairs:
        raise ValueError("Saved pairs differ from native pairing with these descriptors")
    return {"images": len(names), "pairs": len(pairs), "native_pairs_reproduced": True,
            "descriptor_norm_range": [float(norms.min()), float(norms.max())]}


def reuse_retrieval(source, out, report):
    source = source.resolve()
    old = json.loads((source / "run.json").read_text())
    check_retrieval_identity(old, report)
    files = {}
    for name in ("keystone/house_retrieval.h5", "keystone/pairs.json"):
        before = sha256(source / name)
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
        if sha256(target) != before or sha256(source / name) != before:
            raise ValueError(f"Retrieval artifact changed during copy: {name}")
        files[name] = before
    names = sorted(r["image"].removeprefix("inputs/") for r in json.loads((out / "frame_map.json").read_text()))
    pairs = json.loads((out / "keystone/pairs.json").read_text())
    audit = check_retrieval_file(out / "keystone/house_retrieval.h5", names, pairs, report["config"])
    audit.update(source_run=str(source), source_commit=old["source_commit"], files_sha256=files,
                 independent_copies=True, loma_features_matches_or_refinement_reused=False)
    report["retrieval_reuse"] = audit
    report["completed_stages"].append("retrieval")
    report["stage_seconds"]["retrieval"] = 0.0
    write_json(out / "retrieval_reuse.json", audit)
    print(f"Reused retrieval only: {len(names)} images, {len(pairs)} identical native pairs", flush=True)
