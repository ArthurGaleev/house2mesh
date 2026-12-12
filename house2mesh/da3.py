"""One local DA3-Streaming run using the pinned upstream implementation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import gc
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import yaml

from .inputs import inventory, open_photo, sha256, unique_rows, write_json
from .prepare import atomic_image, preparing_run

from .assets import model_path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/Depth-Anything-3"


def config_for(args):
    config = yaml.safe_load((VENDOR / "da3_streaming/configs/base_config.yaml").read_text())
    weights = model_path("da3-streaming")
    config["Weights"] = {"DA3": str(weights / "model.safetensors"),
                         "DA3_CONFIG": str(weights / "config.json"),
                         "SALAD": str(weights / "dino_salad.ckpt")}
    config["Model"].update(device=args.device, chunk_size=args.chunk_size,
                           overlap=args.overlap, align_lib="numpy",
                           save_depth_conf_result=True, save_debug_info=True,
                           delete_temp_files=True)
    config["Loop"]["SIM3_Optimizer"]["lang_version"] = "python"
    config["Loop"]["SALAD"]["batch_size"] = 8
    return config


def prepare(args):
    with preparing_run(args.out, args.photos) as pending:
        return _prepare(args, pending)


def _prepare(args, out):
    source = args.photos.resolve()
    data = inventory(source, args.order)
    rows = unique_rows(data)
    if not 0 < args.overlap < args.chunk_size < len(rows):
        raise ValueError("This upstream streaming runner requires at least two overlapping chunks.")
    write_json(out / "photo_inventory.json", data)
    config = config_for(args)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    report = {"method": "DA3-Streaming + SALAD + Sim3 + TSDF", "status": "preparing",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "unique_inputs": len(rows), "readable_photos": len(data["photos"]),
              "input_sequence_sha256": data["sequence_sha256"],
              "input_content_sha256": data["content_sha256"],
              "command": ["./scripts/stage.sh", "da3", *sys.argv[1:]], "config": config,
              "device": args.device, "cpu_stages": ["image I/O", "FAISS search", "NumPy alignment", "Sim3 optimization", "pointcloud export", "TSDF fusion"],
              "implicit_mps_fallback": False, "quality": "unreviewed",
              "sources": json.loads((ROOT / "runtime/da3/sources.json").read_text()),
              "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                                  [ROOT / "scripts/stage.sh", ROOT / "house2mesh/assets.py", ROOT / "house2mesh/prepare.py", ROOT / "scripts/env_models.sh",
                                   ROOT / "scripts/patch_da3.py", ROOT / "house2mesh/da3.py",
                                   ROOT / "scripts/stages/fuse_da3.py", ROOT / "runtime/da3/uv.lock"]}}
    images = out / "inputs"
    images.mkdir()

    def convert(pair):
        i, row = pair
        original = source / row["name"]
        if sha256(original) != row["sha256"]:
            raise ValueError(f"Changed input: {row['name']}")
        atomic_image(open_photo(original, 1280), images / f"{i:06d}.jpg", quality=95, subsampling=0)
        return {"index": i, "original": row["name"], "image": f"inputs/{i:06d}.jpg"}

    with ThreadPoolExecutor(max_workers=6) as pool:
        mapping = list(pool.map(convert, enumerate(rows)))
    write_json(out / "frame_map.json", mapping)
    report["status"] = "prepared"
    write_json(out / "run.json", report)
    return report


def run(args):
    out = args.out.resolve()
    if args.resume:
        report = json.loads((out / "run.json").read_text())
        if report["status"] != "prepared":
            raise ValueError("Resume is only supported from the prepared stage.")
        data = inventory(args.photos, args.order)
        if data["sequence_sha256"] != report["input_sequence_sha256"]:
            raise ValueError("Input sequence changed since preparation.")
    else:
        report = prepare(args)
    if args.prepare_only:
        print("Prepared", report["unique_inputs"], "photos", flush=True)
        return
    config = report["config"]
    import torch
    from da3_streaming import DA3_Streaming

    if args.device != report["device"]:
        raise ValueError("Device differs from prepared configuration.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing a silent CPU run.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    torch.set_num_threads(6)
    torch.manual_seed(42)
    np.random.seed(42)
    started = time.monotonic()
    report.update(status="running", torch=torch.__version__, chunks_finished=0)
    report["execution_command"] = ["./scripts/stage.sh", "da3", *sys.argv[1:]]
    report["source_sha256"] = {p: sha256(ROOT / p) for p in report["source_sha256"]}
    weights_identity = model_path("da3-streaming/identity.json")
    report["weights"] = json.loads(weights_identity.read_text())
    write_json(out / "run.json", report)

    class RecordedStreaming(DA3_Streaming):
        def process_single_chunk(self, *a, **kw):
            before = time.monotonic()
            prediction = super().process_single_chunk(*a, **kw)
            for field in ("depth", "conf", "extrinsics", "intrinsics"):
                if not np.isfinite(getattr(prediction, field)).all():
                    raise RuntimeError(f"Non-finite {field} from DA3")
            entry = {"range": a[0], "loop": kw.get("is_loop", False),
                     "seconds": round(time.monotonic() - before, 3),
                     "depth_median": float(np.median(prediction.depth))}
            if args.device == "mps":
                entry["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
                entry["mps_driver_bytes"] = torch.mps.driver_allocated_memory()
            with (out / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            if not entry["loop"]:
                report["chunks_finished"] += 1
            write_json(out / "run.json", report)
            return prediction

    try:
        engine = RecordedStreaming(str(out / "inputs"), str(out), config)
        engine.run()
        transforms = [{"scale": 1., "rotation": np.eye(3).tolist(), "translation": [0., 0., 0.]}]
        transforms += [{"scale": float(s), "rotation": np.asarray(r).tolist(),
                       "translation": np.asarray(t).tolist()} for s, r, t in engine.sim3_list]
        write_json(out / "alignment.json", {"chunks": engine.chunk_indices,
                   "transforms_to_first_chunk": transforms,
                   "loop_proposals": [[int(a), int(b)] for a, b in engine.loop_list],
                   "loop_constraints": len(engine.loop_sim3_list)})
        poses = np.loadtxt(out / "camera_poses.txt").reshape(-1, 4, 4)
        if len(poses) != report["unique_inputs"] or not np.isfinite(poses).all():
            raise RuntimeError("Incomplete/non-finite camera export")
        report.update(status="inference_complete", predicted_cameras=len(poses),
                      loop_constraints=len(engine.loop_sim3_list),
                      inference_seconds=round(time.monotonic() - started, 3))
        engine.close()
        del engine
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
        write_json(out / "run.json", report)
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["peak_process_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(out / "run.json", report)
    if not args.skip_mesh:
        # Separate native process avoids mixing Open3D and Torch OpenMP runtimes.
        env = dict(os.environ)
        if sys.platform == "darwin":
            env["DYLD_LIBRARY_PATH"] = str(ROOT / ".local/da3-libs")
        subprocess.run([sys.executable, str(ROOT / "scripts/stages/fuse_da3.py"), "--run", str(out)], check=True, env=env)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--photos", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--order", type=Path)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    cli.add_argument("--chunk-size", type=int, default=30)
    cli.add_argument("--overlap", type=int, default=15)
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--skip-mesh", action="store_true")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
