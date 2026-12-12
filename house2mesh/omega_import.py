"""Verify downloaded Ω shards and assemble the pinned Keystone HDF5 contract."""
from pathlib import Path
import json

import h5py
import numpy as np

from .inputs import sha256, json_digest, write_json
from .omega_sparse import check_pair, SCHEMA
from .omega_compatibility import read_backend_audit


def collect(job_root, result_dirs, backend_audit=None):
    job_root = Path(job_root)
    job = json.loads((job_root / "job.json").read_text())
    if job["schema"] != SCHEMA:
        raise ValueError("Unknown matching schema")
    digest = json_digest(job)
    if sha256(job_root / "observations.npz") != job["observations_sha256"]:
        raise ValueError("Fixed observations differ")
    approved, audit_source = read_backend_audit(backend_audit, digest) if backend_audit else ({}, None)
    found, common_model, sources = {}, None, []
    models = {}
    for directory in result_dirs:
        for manifest in sorted(Path(directory).glob("worker-*.json")):
            worker = json.loads(manifest.read_text())
            if worker["job_sha256"] != digest:
                raise ValueError("Shard belongs to another job")
            model = worker["model_identity"]
            model_hash = json_digest(model)
            if backend_audit and model_hash not in approved:
                raise ValueError("Worker identity was not included in the backend audit")
            if not backend_audit and common_model is not None and common_model != model:
                raise ValueError("Cannot mix backend/precision/source identities")
            common_model = model
            models[model_hash] = model
            sources.append({"manifest": str(manifest.resolve()), "sha256": sha256(manifest),
                            "model_identity_sha256": model_hash})
            for key, entry in worker["pairs"].items():
                index = int(key)
                if not 0 <= index < len(job["pairs"]):
                    raise ValueError("Pair index outside manifest")
                relative = Path(entry["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe shard path")
                path = manifest.parent / relative
                if not path.is_file() or sha256(path) != entry["sha256"]:
                    raise ValueError("Downloaded pair missing or corrupt")
                if index in found and found[index][1]["sha256"] != entry["sha256"]:
                    raise ValueError("Conflicting duplicate pair")
                found[index] = (path, {**entry, "model_identity": model})
    if common_model is None:
        raise ValueError("No worker manifests found")
    identity = common_model if len(models) == 1 else {
        "schema": "omega-audited-runtime-set-v1", "models": models, "backend_audit": audit_source}
    return job, digest, identity, found, sources


def assemble(job_root, result_dirs, target, image_indices=None, pair_indices=None, backend_audit=None):
    target = Path(target)
    if target.exists():
        raise ValueError("Refusing to overwrite a matching artifact")
    job, digest, model, found, sources = collect(job_root, result_dirs, backend_audit=backend_audit)
    image_indices = list(range(len(job["images"]))) if image_indices is None else list(image_indices)
    index_map = {i: n for n,i in enumerate(image_indices)}
    if len(index_map) != len(image_indices):
        raise ValueError("Duplicate subset image")
    if pair_indices is None:
        pair_indices = [k for k,(i,j) in enumerate(job["pairs"]) if i in index_map and j in index_map]
    missing = sorted(set(pair_indices) - set(found))
    if missing:
        raise ValueError(f"Matching incomplete: {len(missing)} required pairs absent")
    if any(i not in index_map or j not in index_map for k in pair_indices for i,j in [job["pairs"][k]]):
        raise ValueError("Pair outside image subset")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".partial")
    counts = []
    with np.load(Path(job_root) / "observations.npz", allow_pickle=False) as observations, h5py.File(pending, "w") as file:
        group = file.create_group("scenes/scene")
        group.attrs["complete"] = False
        group.attrs["model"] = "RoMa-Omega fixed DaD observations"
        group.create_dataset("image_names", data=[job["images"][i]["name"] for i in image_indices], dtype=h5py.string_dtype("utf-8"))
        group.create_dataset("original_image_sizes", data=[job["images"][i]["size_hw"] for i in image_indices], dtype="int32")
        for i,n in index_map.items():
            group.create_dataset(f"features/{n}/feats", data=observations[str(i)], compression="lzf")
        for k in pair_indices:
            i,j = job["pairs"][k]
            pair_model = found[k][1]["model_identity"]
            identity = {"job_sha256": digest, "model": pair_model, "pair": [i,j]}
            values = check_pair(found[k][0], identity, len(observations[str(i)]), len(observations[str(j)]))
            a,b = index_map[i], index_map[j]
            matched = values["matches"]
            if a > b:
                a,b,matched = b,a,matched[:,::-1]
            pair = group.create_group(f"matches/{a}_{b}")
            pair.attrs["image_indices"] = (a,b)
            pair.attrs["complete"] = True
            pair.attrs["model_identity_sha256"] = json_digest(pair_model)
            pair.create_dataset("matches", data=matched, compression="lzf")
            counts.append(len(matched))
        group.attrs["complete"] = True
    pending.replace(target)
    report = {"job_sha256": digest, "model_identity": model, "source_manifests": sources,
              "image_indices": image_indices, "pair_indices": list(pair_indices), "images": len(image_indices),
              "pairs": len(counts), "matches": sum(counts), "nonempty_pairs": sum(n > 0 for n in counts),
              "matches_quantiles": np.percentile(counts,[0,25,50,75,100]).tolist() if counts else [],
              "hdf5_sha256": sha256(target), "observations_sha256": job["observations_sha256"],
              "coordinate_contract": "COLMAP corner pixels; fixed observations shared across all pairs"}
    write_json(target.with_suffix(".import.json"), report)
    return report
