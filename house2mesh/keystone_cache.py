"""Validate complete Keystone matching before reuse in a separate refinement run."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from .inputs import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
CACHE_FILES = ("keystone/house_matches.h5", "keystone/house_retrieval.h5", "keystone/pairs.json")


def matching_signature(source):
    """Bind reuse to matching functions and imports, independently of the solver wrapper."""
    names = {"retrieval_pairs", "match_cached", "matching"}
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.Import, ast.ImportFrom))
             or isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes if isinstance(n, ast.FunctionDef)} != names:
        raise ValueError("Matching stage definitions are missing")
    return hashlib.sha256("\n".join(ast.dump(n, include_attributes=False) for n in nodes).encode()).hexdigest()


def recorded_matching_signature(report):
    if "matching_signature" in report:
        return report["matching_signature"]
    # Older runs predate this signature. Verify the complete recorded file hash
    # against its actual Git source before comparing just the matching code.
    # These reports and their Git revisions predate the scripts/stages/ layout.
    script = "scripts/run_keystone.py"
    expected = report["source_sha256"][script]
    for revision in (report.get("resume_source_commit"), report.get("source_commit")):
        if not revision:
            continue
        result = subprocess.run(["git", "show", f"{revision}:{script}"],
                                cwd=ROOT, capture_output=True)
        if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == expected:
            return matching_signature(result.stdout.decode())
    raise ValueError("Cannot establish the matching source of this older cache")


def check_reuse_identity(old, new):
    independent = new.get("matching_reuse_scope") == "independent_initializer"
    keys = ["device", "input_sequence_sha256", "input_content_sha256", "vendor_identity", "sources"]
    if independent:
        # Raw, uncalibrated LoMa matching/retrieval never reads camera predictions.
        # Only the image artifacts participate in its identity. The new initializer
        # remains separately bound to source/weights/configuration and resume checks.
        if old["config"].get("calibrated") or new["config"].get("calibrated"):
            raise ValueError("Independent-initializer reuse requires uncalibrated matching")
        image_hashes = lambda report: {k: v for k, v in report["input_artifacts_sha256"].items() if k.startswith("inputs/")}
        if not image_hashes(old) or image_hashes(old) != image_hashes(new):
            raise ValueError("Matching reuse differs in prepared images")
    else:
        keys += ["input_artifacts_sha256", "initialization"]
    for key in keys:
        if old[key] != new[key]:
            raise ValueError(f"Matching reuse differs in {key}")
    # Refinement settings and choice of downstream depth do not affect raw matches.
    without_refinement = lambda c: {k: v for k, v in c.items()
                                    if k not in ("refinement_rounds", "refinement_coordinates", "depth_source",
                                                 "initial_component_handling", "gluemap_join_filter")}
    if without_refinement(old["config"]) != without_refinement(new["config"]):
        raise ValueError("Matching reuse requires unchanged matching settings")
    if not {"retrieval", "matching"} <= set(old["completed_stages"]):
        raise ValueError("Source retrieval/matching did not finish")
    if recorded_matching_signature(old) != new["matching_signature"]:
        raise ValueError("Matching implementation differs")
    # Runtime, model pins, precision/device adaptations and dependencies must agree.
    files = ("house2mesh/keystone_runtime.py", "scripts/env_keystone.sh", "scripts/patch_keystone.py",
             "scripts/download_keystone.py", "scripts/setup_keystone.sh", "scripts/link_keystone_openmp.py",
             "runtime/keystone/sources.json", "runtime/keystone/weights.json", "runtime/keystone/uv.lock")
    for name in files:
        if old["source_sha256"][name] != new["source_sha256"][name]:
            raise ValueError(f"Matching dependency differs: {name}")
    if old["config"].get("matcher") == "LoMaR":
        for name in ("house2mesh/keystone_loma.py", "runtime/keystone/loma-r.json"):
            if old["source_sha256"][name] != new["source_sha256"][name]:
                raise ValueError(f"LoMa-R dependency differs: {name}")


def check_match_file(path, image_names, pairs, num_keypoints):
    import h5py
    import numpy as np

    expected = {f"{i}_{j}": (i, j) for i, j in pairs}
    if len(expected) != len(pairs) or any(not 0 <= i < j < len(image_names) for i, j in pairs):
        raise ValueError("Invalid or duplicate cached pairs")
    with h5py.File(path, "r") as file:
        scene = file["scenes/scene"]
        if not scene.attrs.get("complete", False) or list(scene["image_names"].asstr()[:]) != image_names:
            raise ValueError("Match cache is incomplete or has another image order")
        if set(scene["features"]) != {str(i) for i in range(len(image_names))}:
            raise ValueError("Match cache is missing image features")
        for i in range(len(image_names)):
            points = scene[f"features/{i}/feats"][:]
            if points.shape != (num_keypoints, 2) or not np.isfinite(points).all():
                raise ValueError("Invalid cached image features")
        if set(scene["matches"]) != set(expected):
            raise ValueError("Cached matches do not cover exactly the saved pairs")
        for key, indices in expected.items():
            group = scene[f"matches/{key}"]
            matches = group["matches"][:]
            if (not group.attrs.get("complete", False)
                    or tuple(group.attrs["image_indices"]) != indices
                    or matches.ndim != 2 or matches.shape[1] != 2
                    or not np.issubdtype(matches.dtype, np.integer)
                    or (matches.size and (matches.min() < 0 or matches.max() >= num_keypoints))):
                raise ValueError(f"Invalid or incomplete cached pair {key}")
    return {"images": len(image_names), "pairs": len(pairs), "all_features_and_pairs_checked": True}


def reuse_matching(source, out, report):
    source = source.resolve()
    old = json.loads((source / "run.json").read_text())
    check_reuse_identity(old, report)
    names = sorted(r["image"].removeprefix("inputs/")
                   for r in json.loads((out / "frame_map.json").read_text()))
    pairs = json.loads((source / "keystone/pairs.json").read_text())
    files = {}
    for name in CACHE_FILES:
        before = sha256(source / name)
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)  # Independent copies, never writable hard links.
        if sha256(target) != before or sha256(source / name) != before:
            raise ValueError(f"Matching artifact changed during copy: {name}")
        files[name] = before
    audit = check_match_file(out / CACHE_FILES[0], names, pairs, report["config"]["num_keypoints"])
    audit.update(source_run=str(source), files_sha256=files, source_commit=old["source_commit"],
                 matching_signature=report["matching_signature"], same_initialization=old["initialization"] == report["initialization"],
                 reuse_scope=report.get("matching_reuse_scope", "same_initializer"),
                 same_inputs_and_matching_settings=True, independent_copies=True,
                 refinement_and_dense_outputs_reused=False)
    write_json(out / "matching_reuse.json", audit)
    report["matching_reuse"] = audit
    report["completed_stages"] = ["retrieval", "matching"]
    report["stage_seconds"] = {"retrieval": 0.0, "matching": 0.0}
    print(f"Reused complete matching: {audit['images']} images, {audit['pairs']} pairs from {source}", flush=True)


def check_reused_files(out, report):
    for kind in ("matching_reuse", "retrieval_reuse"):
        for name, digest in report.get(kind, {}).get("files_sha256", {}).items():
            if sha256(out / name) != digest:
                raise ValueError(f"Reused matching/retrieval artifact changed: {name}")
