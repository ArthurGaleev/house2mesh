"""One explicit reconstruction run, with all-photo inputs and a small result record."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from .inputs import inventory, sha256, unique_rows, write_json
from .prepare import ROOT, prepare


def source_identity():
    paths = list((ROOT / "house2mesh").glob("*.py"))
    paths += [ROOT / "scripts/stage.sh", ROOT / "pixi.toml", ROOT / "pixi.lock"]
    paths += list((ROOT / "scripts").rglob("*.sh"))
    paths += [ROOT / "scripts/stages/run_reconstruction.py"]
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(paths)}


def validate(args):
    source, out = args.photos.resolve(), args.out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("Output must be outside the input tree and cannot contain it.")
    if args.out.is_symlink() or out.exists():
        raise ValueError("Choose a new output directory; existing results are never overwritten.")
    if args.device not in ("auto", "cpu"):
        raise ValueError("The retained COLMAP/OpenMVS baseline is CPU-only. "
                         "Select a learned recipe for MPS/CUDA inference. See README.md.")
    if args.threads < 1 or args.neighbors < 1 or args.image_side < 160 or args.depth_size < 160:
        raise ValueError("Threads/neighbors must be positive; image/depth sizes must be at least 160.")
    if args.depth_size > args.image_side:
        raise ValueError("Depth size cannot exceed prepared image size.")
    return source, out


def run(args):
    source, out = validate(args)
    started = time.monotonic()
    data = inventory(source, args.order)
    rows = unique_rows(data)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "photo_inventory.json", data)
    report = {"schema": 1, "status": "running", "method": "colmap-openmvs",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "device": "cpu", "requested_device": args.device,
              "platform": platform.platform(), "python": platform.python_version(),
              "command": ["./scripts/stage.sh", "classical", *sys.argv[1:]],
              "config": {"image_side": args.image_side, "depth_size": args.depth_size,
                         "neighbors": args.neighbors, "threads": args.threads,
                         "loop_closures": args.loop_closures},
              "inventory_only": args.inventory_only,
              "input_policy": "all readable photos; exact byte duplicates processed once",
              "readable_photos": len(data["photos"]), "unique_inputs": len(rows),
              "input_sequence_sha256": data["sequence_sha256"],
              "input_content_sha256": data["content_sha256"],
              "source_sha256": source_identity(), "quality": "unreviewed",
              "components": []}
    write_json(out / "run.json", report)
    work = out / ".work"
    try:
        if args.inventory_only:
            report["status"] = "inventory_complete"
        else:
            from .placement import solve
            from .stereo import reconstruct_component
            from .mesh import export_component
            import pycolmap
            import trimesh
            report["versions"] = {"pycolmap": pycolmap.__version__, "trimesh": trimesh.__version__}
            for name in ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh"):
                if shutil.which(name) is None:
                    raise RuntimeError(f"Missing executable {name}; run scripts/bootstrap.sh.")
            stage = prepare(source, work / "prepared", data, args.image_side)
            poses = solve(stage, work, sequence=[row["image"] for row in rows],
                          threads=args.threads, loop_closures=args.loop_closures,
                          neighbors=args.neighbors)
            camera = json.loads((poses / "index.json").read_text())
            names = {row["image"]: row["name"] for row in rows}
            report["unregistered"] = [names[name] for name in camera["unregistered"]]
            report["registered_inputs"] = len(rows) - len(report["unregistered"])
            ordered = sorted(camera["models"], key=lambda item: (-len(item["registered"]), item["id"]))
            for item in ordered:
                component_work = work / f"stereo-{item['id']}"
                component = {"id": item["id"],
                             "registered": [names[name] for name in item["registered"]],
                             "placement": "independent component; arbitrary scale"}
                try:
                    surface = reconstruct_component(stage, poses / item["path"], component_work,
                                                    args.image_side, args.depth_size, args.threads)
                    target = out / "components" / f"component-{item['id']:03d}.glb"
                    info = export_component(poses / item["path"], surface, target, rows)
                    component.update(info, asset=target.relative_to(out).as_posix(),
                                     cameras=target.with_suffix(".cameras.json").relative_to(out).as_posix())
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                    component["error"] = str(exc)
                    print(f"Component {item['id']} failed: {exc}", file=sys.stderr, flush=True)
                finally:
                    commands = component_work / "commands.jsonl"
                    if commands.is_file():
                        component["commands"] = [json.loads(line) for line in commands.read_text().splitlines()]
                    report["components"].append(component)
                    write_json(out / "run.json", report)
            built = [component for component in report["components"] if "asset" in component]
            if not built:
                raise RuntimeError("No component produced a triangle mesh. Inspect run.json and .work/.")
            shutil.copyfile(out / built[0]["asset"], out / "primary.glb")
            report["primary_component"] = built[0]["id"]
            report["primary_sha256"] = sha256(out / "primary.glb")
            report["status"] = "completed" if len(built) == len(ordered) else "partial"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if work.exists() and report["status"] == "completed" and not args.keep_work:
            shutil.rmtree(work)
        report["work_retained"] = work.exists()
        write_json(out / "run.json", report)
    print(f"{report['status']}: {out / 'run.json'}", flush=True)
    return report


def parser():
    cli = argparse.ArgumentParser(description="Run the classical CPU baseline on all ordered RGB photos.")
    cli.add_argument("--photos", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="New output directory (must not already exist).")
    cli.add_argument("--order", type=Path, help="UTF-8 list of every readable relative filename, one per line.")
    cli.add_argument("--inventory-only", action="store_true", help="Record all eligible inputs without reconstruction.")
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--neighbors", type=int, default=10, help="Number of following frames proposed for matching.")
    cli.add_argument("--image-side", type=int, default=1280)
    cli.add_argument("--depth-size", type=int, default=640)
    cli.add_argument("--loop-closures", action="store_true", help="Also retrieve distant candidates; geometry verifies links.")
    cli.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto",
                     help="Current baseline uses CPU. Explicit MPS/CUDA requests fail rather than silently falling back.")
    cli.add_argument("--keep-work", action="store_true", help="Keep successful intermediates; failures are always retained.")
    return cli


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        cli.exit(1, f"Error: {exc}\n")
    except KeyboardInterrupt:
        cli.exit(130, "Interrupted. Partial results remain in the output directory.\n")


if __name__ == "__main__":
    main()
