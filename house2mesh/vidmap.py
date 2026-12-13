"""Native VidMap, native or camera-conditioned depth, and coloured fusion."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .inputs import inventory, open_photo, sha256, unique_rows, write_json
from .mesh_check import verify_mesh
from .prepare import atomic_image, preparing_run

ROOT = Path(__file__).resolve().parents[1]


def calibration_preset(name):
    return "uncalib/geocalib" if name == "geocalib" else "uncalib/base"


def mapping_overrides(temporal_smoothing):
    modes = {"on": (True, True), "off": (False, False),
             "ba-only": (False, True), "gp-only": (True, False)}
    if temporal_smoothing not in modes:
        raise ValueError("Temporal smoothing must be on, off, ba-only or gp-only")
    return tuple(f"mapper.{stage}.temporal.enabled={str(enabled).lower()}"
                 for stage, enabled in zip(("gp", "ba"), modes[temporal_smoothing]))


def prepare(args, out):
    source = args.photos.resolve()
    data = inventory(source, args.order)
    rows = unique_rows(data)
    sizes = [row["original_size"] for row in rows]
    if max(w / h for w, h in sizes) - min(w / h for w, h in sizes) > 1e-6:
        raise ValueError("VidMap monocular input requires a common aspect ratio; explicit image transforms are needed")
    working_side = min(max(size) for size in sizes)
    write_json(out / "photo_inventory.json", data)
    (out / "inputs/cam0").mkdir(parents=True)

    def convert(pair):
        index, row = pair
        path = source / row["name"]
        if sha256(path) != row["sha256"]:
            raise ValueError("Input changed during preparation: " + row["name"])
        name = f"cam0/{index:06d}.png"
        # Native monocular VidMap requires equal raster sizes. Preserve aspect
        # ratio; save lossless copies after EXIF and any required downsampling.
        image = open_photo(path, working_side)
        atomic_image(image, out / "inputs" / name, fmt="PNG")
        return {"index": index, "original": row["name"], "image": "inputs/" + name,
                "working_size": list(image.size),
                "image_scale": image.width / row["original_size"][0]}

    with ThreadPoolExecutor(max_workers=6) as pool:
        mapping = list(pool.map(convert, enumerate(rows)))
    write_json(out / "frame_map.json", mapping)
    sources = json.loads((ROOT / "runtime/vidmap/sources.json").read_text())
    for name, entry in sources.items():
        if isinstance(entry, dict) and "revision" in entry:
            actual = subprocess.check_output(["git", "-C", str(ROOT / "vendor" / name), "rev-parse", "HEAD"], text=True).strip()
            if actual != entry["revision"]:
                raise ValueError(f"Source revision differs for {name}: {actual}")
    report = {"method": method_name(args.depth_source), "status": "prepared",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "command": ["./scripts/stage.sh", "vidmap", *sys.argv[1:]],
              "unique_inputs": len(rows), "readable_photos": len(data["photos"]),
              "input_sequence_sha256": data["sequence_sha256"], "input_content_sha256": data["content_sha256"],
              "sources": sources, "device": args.device, "implicit_mps_fallback": False,
              "config": {"frontend": calibration_preset(args.calibration),
                         "mapping": calibration_preset(args.calibration), "calibration": args.calibration,
                         "matcher": args.matcher, "compile": False, "depth_source": args.depth_source,
                         "depth_window": args.depth_window, "native_depth_window": args.native_depth_window,
                         "temporal_smoothing": args.temporal_smoothing,
                         "depth_scale_filtering": args.depth_scale_filtering,
                         "voxel": args.voxel},
              "cpu_stages": ["COLMAP/PoseLib geometric verification", "complete Ceres global mapping", "consistency filtering", "TSDF fusion"],
              "completed_stages": [], "stage_seconds": {}, "quality": "unreviewed"}
    return report


def method_name(depth_source):
    if depth_source == "camera_only":
        return "VidMap + camera-only export"
    return "VidMap + " + ("native depth priors" if depth_source == "native" else "pose-conditioned DA3") + " + consistent TSDF"


def prepare_reuse(args, out):
    """Reuse certified frontend evidence; run full depth and optimization anew."""
    source = (args.reuse_matches or args.reuse_frontend).resolve()
    old = json.loads((source / "run.json").read_text())
    data = inventory(args.photos.resolve(), args.order)
    if not str(old.get("method", "")).startswith("VidMap + ") or old.get("status") != "completed":
        raise ValueError("Reuse requires a completed native VidMap run")
    if data["sequence_sha256"] != old["input_sequence_sha256"] or data["content_sha256"] != old["input_content_sha256"]:
        raise ValueError("Inputs differ from the completed camera reconstruction")
    if args.voxel != old["config"]["voxel"]:
        raise ValueError("A depth-source comparison must retain the original voxel size")
    if args.matcher != old["config"].get("matcher", "flexglue"):
        raise ValueError("Changing the matcher requires a fresh frontend run")
    if args.reuse_frontend and args.native_depth_window != old["config"].get("native_depth_window", 1):
        raise ValueError("Changing native depth priors requires --reuse-matches, not --reuse-frontend")
    if args.reuse_frontend and args.calibration != old["config"].get("calibration", "da3"):
        raise ValueError("Changing calibration requires --reuse-matches, not --reuse-frontend")
    if args.reuse_depth and args.native_depth_window != old["config"].get("native_depth_window", 1):
        raise ValueError("Reused depth requires the same native depth window")
    for name in ("photo_inventory.json", "frame_map.json", "bootstrap_verticals.json"):
        shutil.copyfile(source / name, out / name)
    (out / "inputs").symlink_to(os.path.relpath(source / "inputs", out), target_is_directory=True)
    if args.reuse_frontend and not args.reuse_depth:
        shutil.copytree(source / "vidmap/mapper_inputs", out / "vidmap/mapper_inputs")
    report = {k: old[k] for k in ("unique_inputs", "readable_photos", "input_sequence_sha256", "input_content_sha256",
               "sources", "cpu_stages")}
    report.update(method=method_name(args.depth_source), status="prepared", quality="unreviewed",
                  started_utc=datetime.now(timezone.utc).isoformat(), command=["./scripts/stage.sh", "vidmap", *sys.argv[1:]],
                  device=args.device, implicit_mps_fallback=False,
                  config={**old["config"], "matcher": args.matcher, "depth_source": args.depth_source,
                          "depth_window": args.depth_window, "native_depth_window": args.native_depth_window,
                          "temporal_smoothing": args.temporal_smoothing,
                          "depth_scale_filtering": args.depth_scale_filtering,
                          "calibration": args.calibration, "frontend": calibration_preset(args.calibration),
                          "mapping": calibration_preset(args.calibration)},
                  completed_stages=[], stage_seconds={},
                  reused_from=str(source), reused_frontend_manifest_sha256=sha256(source / "vidmap/mapper_inputs/manifest.json"),
                  reused_stages=(["automatic keyframe selection", "matching", "loop-closure provenance"]
                                 if args.reuse_matches else
                                 ["matching", "calibration", "sampled depth priors", "geometric verification"]),
                  inherited_viewing_reference=old.get("upright"))
    if args.reuse_matches:
        report["reuse_matches"] = True
    if args.reuse_frontend:
        report["reuse_frontend"] = True
    if args.reuse_matches or args.reuse_frontend:
        report["matching_origin"] = old.get("matching_origin") or {
            "run": str(source), "source_commit": old.get("source_commit"), "omega_identity": old.get("omega_identity")}
    report["reuse_depth"] = args.reuse_depth
    if args.reuse_depth:
        report["reused_stages"].append("native sampled/full depth priors")
        report["depth_origin"] = old.get("depth_origin") or {"run": str(source), "source_commit": old.get("source_commit")}
    return report


def run(args):
    preparing = time.monotonic()
    out = args.out.resolve()
    camera_only = args.depth_source == "camera_only"
    from .vidmap_patch import activate
    patch_identity = activate(args.depth_scale_filtering)
    omega_identity = None
    reused_matching = bool(args.reuse_matches)
    reused_frontend = bool(args.reuse_frontend)
    if args.resume:
        recorded = json.loads((out / "run.json").read_text())
        reused_matching = recorded.get("reuse_matches", False)
        reused_frontend = recorded.get("reuse_frontend", False)
    if args.matcher == "romaomega" and not (reused_matching or reused_frontend):
        from .vidmap_omega import RoMaOmegaModel
        from vidmap.frontend.options.matching import RoMaOmegaOptions
        omega_identity = RoMaOmegaModel.cache_identity(RoMaOmegaOptions())
    if args.resume:
        report = json.loads((out / "run.json").read_text())
        data = inventory(args.photos.resolve(), args.order)
        if (data["sequence_sha256"] != report["input_sequence_sha256"]
                or data["content_sha256"] != report["input_content_sha256"] or args.device != report["device"]):
            raise ValueError("Inputs or device differ from the recorded run.")
        if args.depth_window != report["config"]["depth_window"] or args.voxel != report["config"]["voxel"]:
            raise ValueError("Dense settings differ from the recorded run.")
        if args.native_depth_window != report["config"].get("native_depth_window", 1):
            raise ValueError("Native prior window differs from the recorded run.")
        if args.depth_source != report["config"].get("depth_source", "conditioned"):
            raise ValueError("Depth source differs from the recorded run.")
        if args.matcher != report["config"].get("matcher", "flexglue"):
            raise ValueError("Matcher differs from the recorded run.")
        if args.calibration != report["config"].get("calibration", "da3"):
            raise ValueError("Calibration differs from the recorded run.")
        if args.temporal_smoothing != report["config"].get("temporal_smoothing", "on"):
            raise ValueError("Temporal smoothing differs from the recorded run.")
        if args.depth_scale_filtering != report["config"].get("depth_scale_filtering", "unpatched"):
            raise ValueError("Depth-scale filtering differs from the recorded run.")
        if report.get("vidmap_patch") is not None and report["vidmap_patch"] != patch_identity:
            raise ValueError("Native VidMap implementation changed since preparation")
        if args.reuse_depth != report.get("reuse_depth", False):
            raise ValueError("Depth reuse differs from the recorded run.")
        if omega_identity is not None and report.get("omega_identity") != omega_identity:
            raise ValueError("Omega assets or adapter differ from the recorded run.")
    files = [ROOT / "scripts/stage.sh", ROOT / "house2mesh/assets.py", ROOT / "house2mesh/prepare.py", ROOT / "scripts/env_models.sh",
             ROOT / "house2mesh/vidmap.py", ROOT / "house2mesh/vidmap_reuse.py", ROOT / "house2mesh/dense_geometry.py",
             ROOT / "house2mesh/mesh_check.py", ROOT / "scripts/checks/check_keystone_mesh.py", ROOT / "scripts/checks/check_keystone_mesh.sh",
             ROOT / "house2mesh/vidmap_patch.py", ROOT / "runtime/vidmap/pr70.json", ROOT / "runtime/vidmap/patches/pr70.patch",
             *(p for p in (ROOT / "scripts").rglob("*vidmap*") if p.suffix in (".py", ".sh")), ROOT / "runtime/vidmap/uv.lock",
             ROOT / "runtime/vidmap/sources.json", ROOT / "runtime/da3/uv.lock",
             ROOT / "runtime/da3/sources.json", ROOT / "scripts/patch_da3.py", ROOT / "pixi.lock"]
    if camera_only:
        files += [ROOT / "house2mesh/camera_export.py", ROOT / "house2mesh/imloc_geometry.py"]
    if omega_identity is not None:
        files += [ROOT / "house2mesh/vidmap_omega.py", ROOT / "runtime/vidmap/omega.json"]
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in files if p.is_file()}
    if args.resume and report["source_sha256"] != source_hashes:
        raise ValueError("Pipeline source changed; do not silently reuse its cache")
    with (nullcontext(out) if args.resume else preparing_run(out, args.photos)) as work:
        if not args.resume:
            build = prepare_reuse if args.reuse_frontend or args.reuse_matches else prepare
            report = build(args, work)
            report["stage_seconds"]["prepare"] = round(time.monotonic() - preparing, 3)
            if camera_only:
                report["camera_export_only"] = True
                report["cpu_stages"] = ["COLMAP/PoseLib geometric verification", "complete Ceres global mapping",
                                        "camera export and validation"]
        report["vidmap_patch"] = patch_identity
        if omega_identity is not None:
            report["omega_identity"] = omega_identity
        report["source_sha256"] = source_hashes
        report.setdefault("source_commit", subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        report.setdefault("invocations", []).append({"utc": datetime.now(timezone.utc).isoformat(),
                                                    "command": ["./scripts/stage.sh", "vidmap", *sys.argv[1:]]})
        write_json(work / "run.json", report)
    if args.prepare_only:
        return
    import torch
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; run with GPU access, without implicit CPU fallback.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    report["torch"] = torch.__version__
    env = dict(os.environ, HOUSE2MESH_GRAVITY_PATH=str(out / "bootstrap_verticals.json"))
    commands = [
        ("frontend", [sys.executable, str(ROOT / "scripts/stages/run_vidmap_frontend.py"), str(out / "inputs"), "--output", str(out / "vidmap"), "--device", args.device,
                      "--frontend-conf", report["config"]["frontend"],
                      *(["--cache-depth-maps"] if args.depth_source == "native" else []), f"matcher.name={args.matcher}", "matcher.compile=false", "depth.backend.compile=false",
                      f"depth.backend.window_size={args.native_depth_window}"]),
        ("mapping", [sys.executable, "-m", "vidmap.map", "--mapper-inputs", str(out / "vidmap/mapper_inputs"), "--output", str(out / "vidmap"), "--device", "cpu",
                     "--frontend-conf", report["config"]["frontend"], "--mapping-conf", report["config"]["mapping"],
                     f"frontend.matcher.name={args.matcher}", "frontend.matcher.compile=false", "frontend.depth.backend.compile=false",
                     f"frontend.depth.backend.window_size={args.native_depth_window}",
                     *mapping_overrides(args.temporal_smoothing)]),
        ("cameras", [sys.executable, str(ROOT / "scripts/stages/export_vidmap_cameras.py"), "--run", str(out),
                     *(["--camera-only"] if camera_only else [])]),
    ]
    if not camera_only:
        commands += [
            ("depth", ([sys.executable, str(ROOT / "scripts/stages/depth_native_vidmap.py"), "--run", str(out), "--device", args.device]
                       if args.depth_source == "native" else
                       [str(ROOT / "scripts/stages/depth_vidmap.sh"), "--run", str(out), "--device", args.device, "--window", str(args.depth_window)])),
            ("fusion", [str(ROOT / "scripts/stages/fuse_vidmap.sh"), "--run", str(out), "--voxel", str(args.voxel)]),
            ("checks", ["sh", "scripts/checks/check_keystone_mesh.sh", "--run", str(out)]),
        ]
    if reused_matching or (reused_frontend and args.reuse_depth):
        commands[0] = ("frontend", [sys.executable, str(ROOT / "scripts/stages/rebuild_vidmap_priors.py"),
                                    "--run", str(out), "--device", args.device])
    for stage, command in commands:
        if stage in report["completed_stages"]:
            continue
        start = time.monotonic()
        report.update(status="running", stage=stage)
        report.setdefault("stage_attempts", []).append({"stage": stage,
            "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running"})
        report.setdefault("stage_commands", {})[stage] = command
        write_json(out / "run.json", report)
        print("Starting", stage, flush=True)
        try:
            with (out / f"{stage}.log").open("a") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        except BaseException as exc:
            report = json.loads((out / "run.json").read_text())
            report.update(status="failed", error=str(exc))
            report["stage_attempts"][-1].update(status="failed", seconds=round(time.monotonic() - start, 3))
            write_json(out / "run.json", report)
            raise
        report = json.loads((out / "run.json").read_text())
        report["stage_attempts"][-1].update(status="completed", seconds=round(time.monotonic() - start, 3))
        report["completed_stages"].append(stage)
        report["stage_seconds"][stage] = round(time.monotonic() - start, 3)
        report["elapsed_seconds"] = sum(report["stage_seconds"].values())
        report.pop("error", None)
        write_json(out / "run.json", report)
    if camera_only:
        from .camera_export import check_camera_export
        check_camera_export(out, report)
    else:
        verify_mesh(out, report)
    finished = datetime.now(timezone.utc)
    report.update(status="cameras_exported" if camera_only else "completed", stage="completed", finished_utc=finished.isoformat(),
                  total_reconstruction_seconds=round((finished - datetime.fromisoformat(report["started_utc"])).total_seconds(), 3),
                  runtime_note="Wall time from preparation, including integration/retry gaps; stage times exclude reused cache computation. Frontend evidence reuse, when present, is listed in reused_stages.")
    write_json(out / "run.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--photos", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--order", type=Path)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    cli.add_argument("--matcher", choices=["flexglue", "romav2", "romaomega"], default="flexglue")
    cli.add_argument("--calibration", choices=["da3", "geocalib"], default="da3",
                     help="Native paired frontend/mapping calibration preset")
    cli.add_argument("--temporal-smoothing", choices=["on", "off", "ba-only", "gp-only"], default="on",
                     help="Native temporal priors: both GP/BA on, both off, BA only, or GP only")
    cli.add_argument("--depth-scale-filtering", choices=["unpatched", "pr70"], default="unpatched",
                     help="Pinned native BA masks, or the complete pinned upstream depth-scale fix")
    cli.add_argument("--depth-window", type=int, default=12)
    cli.add_argument("--native-depth-window", type=int, default=1,
                     help="Odd number of selected views jointly processed for native DA3 priors")
    output = cli.add_mutually_exclusive_group()
    output.add_argument("--depth-source", choices=["conditioned", "native"], default="conditioned")
    output.add_argument("--camera-only", action="store_const", dest="depth_source", const="camera_only",
                        help="Keep native depth priors for mapping and export checked cameras without meshing")
    reuse = cli.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-frontend", type=Path, help="Reuse certified frontend evidence; rerun the complete native optimizer")
    reuse.add_argument("--reuse-matches", type=Path,
                       help="Reuse certified raw matches; regenerate native priors and geometric verification")
    cli.add_argument("--reuse-depth", action="store_true",
                     help="With frontend or match reuse, retain native depth priors; reoptimize all scales")
    cli.add_argument("--voxel", type=float, default=.04)
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.depth_window < 3 or args.voxel <= 0:
        cli.error("Require at least 3 views per depth window and positive voxel size")
    if args.native_depth_window < 1 or args.native_depth_window % 2 != 1:
        cli.error("Native depth window must be a positive odd integer")
    if args.reuse_depth and not (args.reuse_matches or args.reuse_frontend or args.resume):
        cli.error("--reuse-depth requires --reuse-matches, --reuse-frontend, or a resumed reuse run")
    run(args)


if __name__ == "__main__":
    main()
