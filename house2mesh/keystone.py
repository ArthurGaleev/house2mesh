"""Refine VidMap, GLUEMAP or Solv3R cameras with Keystone and export cameras or a mesh."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .inputs import inventory, sha256, write_json
from .mesh_check import verify_mesh
from .prepare import preparing_run
from .keystone_cache import check_reused_files, matching_signature, reuse_matching

ROOT = Path(__file__).resolve().parents[1]
MATCHERS = {"loma-b": "LoMaB", "loma-r": "LoMaR", "romaomega": "RoMa-Omega"}


def code_identity():
    files = [ROOT / "house2mesh/assets.py", ROOT / "house2mesh/prepare.py", ROOT / "scripts/env_models.sh",
             Path(__file__), ROOT / "scripts/stage.sh", ROOT / "scripts/stages/export_vidmap_cameras.py",
             ROOT / "house2mesh/mesh_check.py", ROOT / "house2mesh/camera_export.py",
             ROOT / "scripts/stages/depth_vidmap.py", ROOT / "scripts/stages/depth_vidmap.sh",
             ROOT / "scripts/stages/fuse_vidmap.py", ROOT / "scripts/stages/fuse_vidmap.sh", ROOT / "house2mesh/dense_geometry.py",
             *sorted((ROOT / "house2mesh").glob("keystone_*.py")),
             *(p for p in (ROOT / "scripts").rglob("*keystone*") if p.suffix in (".py", ".sh")),
             *sorted((ROOT / "runtime/keystone").glob("*.json")), ROOT / "runtime/keystone/uv.lock",
             ROOT / "runtime/da3/sources.json", ROOT / "runtime/da3/uv.lock", ROOT / "scripts/patch_da3.py",
             ROOT / "house2mesh/solv3r.py", ROOT / "house2mesh/solv3r_prepare.py",
             ROOT / "scripts/setup_solv3r.sh", ROOT / "runtime/solv3r/sources.json",
             ROOT / "house2mesh/omega_import.py", ROOT / "house2mesh/omega_compatibility.py",
             ROOT / "house2mesh/omega_sparse.py", ROOT / "runtime/vidmap/omega.json"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files if p.is_file()}


def vendor_identity():
    result = {}
    for name, source in json.loads((ROOT / "runtime/keystone/sources.json").read_text()).items():
        if not isinstance(source, dict) or "url" not in source:
            continue
        folder = ROOT / "vendor" / name
        revision = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
        if revision != source["revision"]:
            raise ValueError(f"Unexpected {name} revision: {revision}")
        diff = subprocess.check_output(["git", "-C", str(folder), "diff", "--binary"])
        result[name] = {"revision": revision, "patch_sha256": hashlib.sha256(diff).hexdigest()}
    return result


def prepare(args, out):
    source = args.init_run.resolve()
    old = json.loads((source / "run.json").read_text())
    gluemap = args.initializer == "gluemap"
    if gluemap:
        from .keystone_import import check_gluemap_source
        check_gluemap_source(source, old)
    elif not old["method"].startswith("VidMap + "):
        raise ValueError("Initialization requires a VidMap run")
    elif old["status"] == "cameras_exported":
        from .camera_export import check_camera_export
        checked = check_camera_export(source, old)
        model = {name for name in checked["files_sha256"] if name.startswith("vidmap/rec/")}
        actual = {str(p.relative_to(source)) for p in (source / "vidmap/rec").glob("*.bin")}
        if not model or model != actual:
            raise ValueError("VidMap camera export differs from its native sparse model")
    elif old["status"] != "completed":
        raise ValueError("Initialization requires completed VidMap cameras or mesh")
    photos = inventory(args.photos.resolve())
    for field in ("sequence_sha256", "content_sha256"):
        if photos[field] != old["input_" + field]:
            raise ValueError("Original photos differ from the initialization")
    for name in ("photo_inventory.json", "frame_map.json"):
        shutil.copyfile(source / name, out / name)
    if gluemap:
        from .keystone_import import import_gluemap_cameras, prepare_images
        image_audit = prepare_images(source, out, args.reuse_matches_run or args.reuse_retrieval_run)
        import_audit = import_gluemap_cameras(source, out)
    else:
        (out / "inputs").symlink_to(os.path.relpath(source / "inputs", out), target_is_directory=True)
        shutil.copytree(source / "vidmap/rec", out / "initial/sparse")
    # Reuse only a visually established viewing reference; it is not a gravity measurement.
    report = {"method": "Keystone · VidMap initialization · Conditioned DA3", "status": "prepared",
              "quality": "unreviewed", "started_utc": datetime.now(timezone.utc).isoformat(),
              "device": args.device, "implicit_mps_fallback": False,
              "unique_inputs": old["unique_inputs"], "readable_photos": old["readable_photos"],
              "input_sequence_sha256": photos["sequence_sha256"], "input_content_sha256": photos["content_sha256"],
              "reused_from": str(source), "inherited_viewing_reference": old.get("upright"),
              "initialization": {"run": str(source), "source_commit": old.get("source_commit"), "config": old["config"]},
              "config": {"matcher": MATCHERS[args.matcher], "num_keypoints": 4096, "layout": "sequence", "chunk_size": 60,
                         "retrieval_neighbors": 20, "shared_camera": True, "camera_model": "PINHOLE",
                         "refine_principal_point": True, "calibrated": False, "refinement_rounds": args.refinement_rounds,
                         "refinement_coordinates": args.refinement_coordinates,
                         "depth_source": "conditioned", "depth_window": args.depth_window, "voxel": args.voxel},
              "sources": json.loads((ROOT / "runtime/keystone/sources.json").read_text()),
              "cpu_stages": ["PoseLib verification", "native Keystone triangulation and Ceres BA", "TSDF fusion"],
              "completed_stages": [], "stage_seconds": {}, "command": ["./scripts/stage.sh", "keystone", *sys.argv[1:]],
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_sha256": code_identity(), "vendor_identity": vendor_identity(),
              "matching_signature": matching_signature((ROOT / "scripts/stages/run_keystone.py").read_text())}
    report["camera_export_only"] = args.camera_only
    if args.camera_only:
        report["method"] = report["method"].replace("Conditioned DA3", "Camera-only export")
        report["config"]["depth_source"] = "camera_only"
    if gluemap:
        report['config']['initial_component_handling'] = import_audit['component_policy']
        if getattr(args, 'gluemap_join_filter', 'none') == 'dg':
            from .keystone_join_filter import freeze_join_filter
            report['join_filter'] = freeze_join_filter(source, out)
            report['config']['gluemap_join_filter'] = 'dg'
        report["method"] = report["method"].replace("VidMap", "GLUEMAP " + old["config"]["chosen_model"])
        # GLUEMAP is read through Keystone's ordinary COLMAP camera importer.
        report["initializer"] = "colmap"
        report["initialization"] = {"model": "gluemap", "backbone": old["config"]["chosen_model"],
                                    "run": str(source), "source_commit": old.get("source_commit"),
                                    "config": old["config"], "import": import_audit, "images": image_audit}
        report["matching_reuse_scope"] = "independent_initializer"
        if (source / "meshing_reference.json").is_file() and not args.meshing_reference_run:
            shutil.copyfile(source / "meshing_reference.json", out / "meshing_reference.json")
            report["inherited_meshing_reference"] = str(source / "meshing_reference.json")
    # Bind caches to every prepared raster and the copied initial model, not just a run name.
    paths = [out / r["image"] for r in json.loads((out / "frame_map.json").read_text())]
    paths += sorted((out / "initial/sparse").glob("*.bin"))
    if gluemap:
        paths += [out / "photo_inventory.json", out / "frame_map.json",
                  out / "initial/gluemap-import.json", out / "initial/camera_export_check.json"]
        if (out / "meshing_reference.json").is_file():
            paths.append(out / "meshing_reference.json")
        if 'join_filter' in report:
            paths.append(out / 'initial/gluemap-join-filter.json')
    report["input_artifacts_sha256"] = {str(p.relative_to(out)): sha256(p) for p in paths}
    prepare_comparison(args, out, report)
    if args.reuse_matches_run:
        reuse_matching(args.reuse_matches_run, out, report)
    if getattr(args, "omega_import", None):
        from .keystone_omega import import_matching
        import_matching(args.omega_import, out, report)
    write_json(out / "run.json", report)
    return report


def prepare_comparison(args, out, report):
    if args.meshing_reference_run:
        from .keystone_units import freeze_reference
        freeze_reference(args.meshing_reference_run, out, report)
    if args.reuse_retrieval_run:
        from .keystone_retrieval import reuse_retrieval
        reuse_retrieval(args.reuse_retrieval_run, out, report)
    if report["config"]["matcher"] == "LoMaR":
        report["matcher_checkpoint"] = json.loads((ROOT / "runtime/keystone/loma-r.json").read_text())


def run(args):
    preparing = time.monotonic()
    out = args.out.resolve()
    if args.resume:
        report = json.loads((out / "run.json").read_text())
    else:
        with preparing_run(out, args.photos) as pending:
            if args.initializer == "solv3r":
                from .solv3r_prepare import prepare_solv3r
                report = prepare_solv3r(args, pending)
            else:
                report = prepare(args, pending)
            report["stage_seconds"]["prepare"] = round(time.monotonic() - preparing, 3)
            write_json(pending / "run.json", report)
    if args.resume:
        if report["source_sha256"] != code_identity():
            raise ValueError("Pipeline source changed; do not silently reuse its cache")
        if report["vendor_identity"] != vendor_identity():
            raise ValueError("Vendor source changed; do not silently reuse its cache")
        if (report["device"], report["config"]["depth_window"], report["config"]["voxel"],
                report["config"]["refinement_rounds"]) != (args.device, args.depth_window, args.voxel, args.refinement_rounds):
            raise ValueError("Runtime settings differ from the recorded run")
        if report["config"].get("refinement_coordinates", "native") != args.refinement_coordinates:
            raise ValueError("Refinement coordinates differ from the recorded run")
        if report['config'].get('gluemap_join_filter', 'none') != getattr(args, 'gluemap_join_filter', 'none'):
            raise ValueError('GLUEMAP join filter differs from the recorded run')
        if args.reuse_matches_run and str(args.reuse_matches_run.resolve()) != report.get("matching_reuse", {}).get("source_run"):
            raise ValueError("Matching source differs from the recorded run")
        if report["config"]["matcher"] != MATCHERS[args.matcher]:
            raise ValueError("Matcher differs from the recorded run")
        if args.matcher == "romaomega":
            from .keystone_omega import check_import
            check_import(args.omega_import, out, report)
        for argument, key in ((args.reuse_retrieval_run, "retrieval_reuse"), (args.meshing_reference_run, "meshing_reference")):
            if (str(argument.resolve()) if argument else None) != report.get(key, {}).get("source_run"):
                raise ValueError(f"{key} source differs from the recorded run")
        imported_gluemap = report.get("initialization", {}).get("model") == "gluemap"
        expected_initializer = "gluemap" if imported_gluemap else report.get("initializer", "colmap")
        if expected_initializer != args.initializer:
            raise ValueError("Initializer model differs from the recorded run")
        if bool(report.get("camera_export_only")) != args.camera_only:
            raise ValueError("Camera-only scope differs from the recorded run")
        if args.initializer in ("colmap", "gluemap"):
            if Path(report["reused_from"]) != args.init_run.resolve():
                raise ValueError("Initialization differs from the recorded run")
        else:
            from .solv3r import identity
            if identity() != report["initializer_sources"]:
                raise ValueError("Solv3R source identity changed")
            reference = str(args.reference_run.resolve()) if args.reference_run else None
            if reference != report["reused_from"]:
                raise ValueError("Input/viewing reference differs from the recorded run")
        current = inventory(args.photos.resolve())
        for field in ("sequence_sha256", "content_sha256"):
            if current[field] != report["input_" + field]:
                raise ValueError("Original input identity changed")
        for name, digest in report["input_artifacts_sha256"].items():
            if sha256(out / name) != digest:
                raise ValueError(f"Prepared input changed: {name}")
        check_reused_files(out, report)
        if args.camera_only and "camera_export" in report:
            from .camera_export import check_camera_export
            check_camera_export(out, report)
            print("Verified saved camera export:", out, flush=True)
            return
    if args.prepare_only:
        return
    verifying = time.monotonic()
    os.environ["HOUSE2MESH_DEVICE"] = args.device
    from .keystone_runtime import device_name
    device_name()
    if args.matcher != "romaomega":
        subprocess.run([sys.executable, "scripts/download_keystone.py", "--verify-only"], cwd=ROOT, check=True)
    if report["config"]["matcher"] == "LoMaR":
        subprocess.run([sys.executable, "scripts/download_keystone_loma_r.py", "--verify-only"], cwd=ROOT, check=True)
    report["stage_seconds"].setdefault("runtime_checks", round(time.monotonic() - verifying, 3))
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, out, report)


def run_locked(args, out, report):
    commands = [(stage, [sys.executable, "scripts/stages/run_keystone.py", "--run", str(out), "--stage", stage])
                for stage in ("initial", "retrieval", "matching", "refinement", "cameras")]
    if not args.camera_only:
        commands += [("depth", ["sh", "scripts/stages/depth_vidmap.sh", "--run", str(out), "--device", args.device,
                           "--window", str(args.depth_window), "--unit-invariant-cameras"]),
                 ("fusion", ["sh", "scripts/stages/fuse_vidmap.sh", "--run", str(out), "--voxel", str(args.voxel)]),
                 ("checks", ["sh", "scripts/checks/check_keystone_mesh.sh", "--run", str(out)]),
                 ("components", [sys.executable, "scripts/stages/mesh_keystone_components.py", "--run", str(out)])]
    for stage, command in commands:
        if stage in report["completed_stages"]:
            continue
        report.update(status="running", stage=stage)
        report.setdefault("stage_commands", {})[stage] = command
        write_json(out / "run.json", report)
        started = time.monotonic()
        print(datetime.now().isoformat(), "Starting", stage, flush=True)
        try:
            with (out / f"{stage}.log").open("a") as log:
                with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
                    if process.wait():
                        raise RuntimeError(f"{stage} exited with status {process.returncode}")
        except BaseException as exc:
            report = json.loads((out / "run.json").read_text())
            report.update(status="failed", error=str(exc))
            write_json(out / "run.json", report)
            raise
        report = json.loads((out / "run.json").read_text())
        report["completed_stages"].append(stage)
        report["stage_seconds"][stage] = round(time.monotonic() - started, 3)
        report["elapsed_seconds"] = sum(report["stage_seconds"].values())
        report.pop("error", None)
        write_json(out / "run.json", report)
    check_reused_files(out, report)
    if args.matcher == "romaomega":
        from .keystone_omega import check_import
        check_import(args.omega_import, out, report)
    if args.camera_only:
        sealing = time.monotonic()
        from scripts.stages.export_keystone_camera_only import export_viewing_frames
        from .camera_export import seal_camera_export
        export_viewing_frames(out, Path(report["reused_from"]) if report.get("reused_from") else out)
        seal_camera_export(out)
        report = json.loads((out / "run.json").read_text())
        report["stage_seconds"]["camera_checks"] = round(time.monotonic() - sealing, 3)
        report["elapsed_seconds"] = sum(report["stage_seconds"].values())
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      total_reconstruction_seconds=report["elapsed_seconds"])
        write_json(out / "run.json", report)
        print("Completed checked camera export:", out, flush=True)
        return
    verify_mesh(out, report)
    for component in report["components"]:
        if component.get("asset") and component["run"] != ".":
            child = out / component["run"]
            verify_mesh(child, json.loads((child / "run.json").read_text()))
    coverage = report["component_coverage"]
    unplaced = report["coverage"]["unsupported_native_poses"]
    report.update(status="completed", stage="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                  total_reconstruction_seconds=report["elapsed_seconds"],
                  result_note=f"Keystone mesh completed: {coverage['primary_cameras']} main-component cameras; "
                  f"{coverage['independent_track_components'] - 1} separate groups with unverified placement; "
                  f"{unplaced} unsupported poses. Visual comparison pending.")
    write_json(out / "run.json", report)
    print("Completed mesh:", out / "primary.glb", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--photos", type=Path, required=True)
    cli.add_argument("--initializer", choices=["colmap", "gluemap", "solv3r"], default="colmap")
    cli.add_argument("--init-run", type=Path, help="Completed VidMap or checked GLUEMAP cameras")
    cli.add_argument("--reference-run", type=Path, help="Optional VidMap input, mesh-unit and viewing reference; never Solv3R geometry")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    cli.add_argument("--depth-window", type=int, default=12)
    cli.add_argument("--voxel", type=float, default=.04)
    cli.add_argument("--refinement-rounds", type=int, default=5, help="Native outer triangulation/BA rounds")
    cli.add_argument("--refinement-coordinates", choices=["native", "conditioned"], default="native",
                     help="Explicit component coordinate conditioning before native refinement; restores input frame/units afterward")
    cli.add_argument('--gluemap-join-filter', choices=['none', 'dg'], default='none',
                     help='Require cached DG++ >0.8 for links across GLUEMAP seed components or to unplaced images')
    cli.add_argument("--matcher", choices=["loma-b", "loma-r", "romaomega"], default="loma-b")
    cli.add_argument("--omega-import", type=Path, help="Verified complete sparse Omega job/results request; replaces retrieval and LoMa matching")
    cli.add_argument("--meshing-reference-run", type=Path, help="Optional completed Keystone control for shared consecutive-camera baseline units; export only")
    cli.add_argument("--reuse-retrieval-run", type=Path, help="Reuse identical MegaLoc retrieval/pairs, recomputing all LoMa features and matches")
    cli.add_argument("--reuse-matches-run", type=Path, help="Completed matching from an otherwise identical Keystone run")
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument("--camera-only", action="store_true", help="Refine and seal cameras for Ω; skip DA3 depth/mesh")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if (args.matcher == "romaomega") != bool(args.omega_import):
        cli.error("Use --matcher romaomega together with --omega-import")
    if args.omega_import and (args.reuse_matches_run or args.reuse_retrieval_run or args.initializer == "solv3r"):
        cli.error("Omega import supplies the fixed matching graph and requires a saved camera initializer")
    if args.gluemap_join_filter != 'none' and args.initializer != 'gluemap':
        cli.error('DG++ join filtering requires a GLUEMAP initializer')
    if args.reuse_retrieval_run and args.reuse_matches_run:
        cli.error("Select retrieval-only or full matching reuse, not both")
    if args.depth_window < 3 or args.voxel <= 0 or args.refinement_rounds < 1:
        cli.error("Require at least three depth views, positive voxel size and at least one refinement round")
    if args.initializer in ("colmap", "gluemap") and (not args.init_run or args.reference_run):
        cli.error("Imported initialization requires --init-run and does not use --reference-run")
    if args.initializer == "solv3r" and args.init_run:
        cli.error("Solv3R estimates its own cameras; --reference-run is only for inputs/meshing units/viewing")
    run(args)


if __name__ == "__main__":
    main()
