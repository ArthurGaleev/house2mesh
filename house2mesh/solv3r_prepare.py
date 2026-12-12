"""Prepare independent Solv3R initialization with optional, certified input reuse."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .inputs import inventory, open_photo, sha256, unique_rows, write_json
from .prepare import atomic_image
from .keystone_cache import matching_signature, reuse_matching

ROOT = Path(__file__).resolve().parents[1]


def prepare_solv3r(args, out):
    from .keystone import code_identity, vendor_identity, prepare_comparison
    from .solv3r import identity
    photos = args.photos.resolve()
    pins = identity()
    data = inventory(photos)
    source = args.reference_run.resolve() if args.reference_run else None
    old = None
    if source:
        old = json.loads((source / "run.json").read_text())
        if old["status"] != "completed" or not old["method"].startswith("VidMap + "):
            raise ValueError("The optional comparison reference must be completed VidMap")
        if any(data[k] != old["input_" + k] for k in ("sequence_sha256", "content_sha256")):
            raise ValueError("Original photos differ from the prepared-input reference")
    if source:
        for name in ("photo_inventory.json", "frame_map.json"):
            shutil.copyfile(source / name, out / name)
        (out / "inputs").symlink_to(os.path.relpath(source / "inputs", out), target_is_directory=True)
        shutil.copytree(source / "vidmap/rec", out / "reference/sparse")
    else:
        rows = unique_rows(data)
        side = min(max(row["original_size"]) for row in rows)
        mapping = []
        (out / "inputs/cam0").mkdir(parents=True)
        for i, row in enumerate(rows):
            original = photos / row["name"]
            if sha256(original) != row["sha256"]:
                raise ValueError("Original changed during preparation")
            image = open_photo(original, side)
            name = f"inputs/cam0/{i:06d}.png"
            atomic_image(image, out / name, fmt="PNG")
            mapping.append({"index": i, "original": row["name"], "image": name,
                            "working_size": list(image.size), "image_scale": image.width / row["original_size"][0]})
        write_json(out / "photo_inventory.json", data)
        write_json(out / "frame_map.json", mapping)
    mapping = json.loads((out / "frame_map.json").read_text())
    report = {"method": "Keystone · Solv3R initialization · Conditioned DA3", "status": "prepared", "quality": "unreviewed",
              "initializer": "solv3r", "initializer_sources": pins,
              "initialization": {"model": "solv3r", "calls": 16, "chunk_size": 60, "native_alignment": True},
              "started_utc": datetime.now(timezone.utc).isoformat(), "device": args.device, "implicit_mps_fallback": False,
              "unique_inputs": len(mapping), "readable_photos": len(data["photos"]),
              "input_sequence_sha256": data["sequence_sha256"], "input_content_sha256": data["content_sha256"],
              "reused_from": str(source) if source else None,
              "inherited_viewing_reference": old.get("upright") if old else None,
              "config": {"matcher": {"loma-b": "LoMaB", "loma-r": "LoMaR"}[args.matcher], "num_keypoints": 4096, "layout": "sequence", "chunk_size": 60,
                         "retrieval_neighbors": 20, "shared_camera": True, "camera_model": "PINHOLE",
                         "refine_principal_point": True, "calibrated": False, "refinement_rounds": args.refinement_rounds,
                         "refinement_coordinates": args.refinement_coordinates,
                         "depth_source": "conditioned", "depth_window": args.depth_window, "voxel": args.voxel},
              "sources": json.loads((ROOT / "runtime/keystone/sources.json").read_text()),
              "cpu_stages": ["native Solv3R ray fitting", "native chunk alignment", "PoseLib verification", "Keystone triangulation/Ceres BA", "TSDF fusion"],
              "completed_stages": [], "stage_seconds": {}, "command": ["./scripts/stage.sh", "keystone", *sys.argv[1:]],
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_sha256": code_identity(), "vendor_identity": vendor_identity(),
              "matching_signature": matching_signature((ROOT / "scripts/stages/run_keystone.py").read_text())}
    paths = [out / row["image"] for row in mapping] + sorted((out / "reference/sparse").glob("*.bin"))
    report["input_artifacts_sha256"] = {str(path.relative_to(out)): sha256(path) for path in paths}
    report["matching_reuse_scope"] = "independent_initializer"
    report["camera_export_only"] = args.camera_only
    if args.camera_only:
        report["method"] = report["method"].replace("Conditioned DA3", "Camera-only export")
        report["config"]["depth_source"] = "camera_only"
    prepare_comparison(args, out, report)
    if args.reuse_matches_run:
        reuse_matching(args.reuse_matches_run, out, report)
    write_json(out / "run.json", report)
    return report
