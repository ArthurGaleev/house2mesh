"""Compare native joint GeoCalib iteration limits on a saved, identical selection.

Run with scripts/env_vidmap.sh. This diagnostic never changes a reconstruction
cache. Field prediction is stochastic; each seeded pair reuses identical fields
and the native initialization, optimizer and stopping rule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import h5py
import numpy as np
import torch

from house2mesh.inputs import sha256, write_json
from vidmap.frontend.geocalib import (
    _load_geocalib_model, _release_geocalib_model, calibrate_shared_intrinsics,
    geocalib_cache_identity,
)
from vidmap.utils.device import resolve_device


def array(tensor):
    return tensor.detach().cpu().numpy()


def field_identity(data):
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                  "sha256": hashlib.sha256(array(value).tobytes()).hexdigest()}
            for key, value in data.items() if isinstance(value, torch.Tensor)}


def replay(optimizer, data, limit, scale_to_pixels, log_path):
    """Observe the native implementation without replacing any solver arithmetic."""
    import geocalib.lm_optimizer as lm

    original_stop = lm.early_stop
    original_update = optimizer.update_estimate
    assert optimizer.shared_intrinsics, "Expected a joint shared-focal fit"
    trace = []
    last_focal = None

    def observe_update(*args, **kwargs):
        nonlocal last_focal
        camera, gravity = original_update(*args, **kwargs)
        last_focal = array(camera.f[0]).tolist()
        return camera, gravity

    def observe_stop(new_cost, prev_cost, atol, rtol):
        stopped = original_stop(new_cost, prev_cost, atol, rtol)
        trace.append({"step": len(trace) + 1, "mean_cost": float(new_cost.mean()),
                      "cost_per_view": array(new_cost).tolist(),
                      "maximum_cost_change": float((new_cost - prev_cost).abs().max()),
                      "native_stop": bool(stopped),
                      "focal_pixels": (np.asarray(last_focal) * scale_to_pixels).tolist()})
        if len(trace) % 25 == 0 or stopped:
            print(f"limit={limit} step={len(trace)} cost={trace[-1]['mean_cost']:.9g} "
                  f"focal={trace[-1]['focal_pixels']} converged={stopped}", flush=True)
        return stopped

    optimizer.num_steps = optimizer.conf.num_steps = limit
    optimizer.update_estimate = observe_update
    lm.early_stop = observe_stop
    started = time.monotonic()
    try:
        with torch.no_grad():
            result = optimizer(data)
        if data["up_field"].device.type == "mps":
            torch.mps.synchronize()
    finally:
        lm.early_stop = original_stop
        optimizer.update_estimate = original_update
    write_json(log_path, trace)
    camera = result["camera"]
    report = {
        "limit": limit, "steps": len(trace), "converged": trace[-1]["native_stop"],
        "shared_intrinsics": optimizer.shared_intrinsics,
        "seconds": time.monotonic() - started,
        "focal_pixels": (array(camera.f[0]) * scale_to_pixels).tolist(),
        "focal_uncertainty_px": (array(result["focal_uncertainty"]) * scale_to_pixels[1]).tolist(),
        "initial_mean_cost": float(result["initial_cost"].mean()),
        "final_mean_cost": float(result["final_cost"].mean()),
        "final_cost_per_view": array(result["final_cost"]).tolist(),
        "gravity": array(result["gravity"]._data).tolist(),
    }
    assert report["steps"] == int(result["stop_at"][0])
    assert np.isfinite(report["focal_pixels"]).all()
    assert np.isfinite(report["focal_uncertainty_px"]).all()
    assert min(report["focal_pixels"]) > 0
    return report, array(camera.K)


def check(args):
    source, out = args.source.resolve(), args.out.resolve()
    if out.exists():
        raise ValueError("Use a new diagnostic output directory")
    if args.limit <= 30:
        raise ValueError("The higher limit must exceed the native 30 steps")
    out.mkdir(parents=True)
    cache = source / "vidmap/prior_rebuild/reused"
    batch_path, individual_path = [cache / name for name in
                                  ("geocalib_batch.h5", "geocalib_per_image.h5")]
    source_files = {str(p): sha256(p) for p in (batch_path, individual_path)}
    with h5py.File(batch_path, "r") as h:
        saved = h["batch_calibration"]
        names = saved["topk_images"].asstr()[:].tolist()
        original_K = saved["K"][:]
        original_std = saved["focal_std_px"][:]
    with h5py.File(individual_path, "r") as h:
        metadata = json.loads(h.attrs["vidmap_cache_metadata"])
        individual_names = metadata["expected_items"]
        ranked = sorted(individual_names, key=lambda name: float(h[name]["focal_std_px"][0]))
    assert len(names) == 30 and names == ranked[:30], "Changed joint-fit selection/order"
    frame_map = {row["image"].removeprefix("inputs/"): row
                 for row in json.loads((source / "frame_map.json").read_text())}
    images = [{"name": name, "original": frame_map[name]["original"],
               "sha256": sha256(source / "inputs" / name)} for name in names]
    source_report = json.loads((source / "run.json").read_text())
    report = {
        "status": "running", "kind": "calibration_diagnostic",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "source": str(source), "images": images,
        "selection": "same ordered 30 lowest saved per-view focal uncertainties",
        "source_cache_sha256": source_files,
        "source_input_content_sha256": source_report["input_content_sha256"],
        "source_input_sequence_sha256": source_report["input_sequence_sha256"],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": sha256(Path(__file__)), "geocalib": geocalib_cache_identity(),
        "torch": torch.__version__, "requested_device": args.device,
        "original_K": original_K.tolist(), "original_focal_uncertainty_px": original_std.tolist(),
        "limit": args.limit, "seeds": args.seeds, "pairs": [],
        "scope": "Calibration only; no mapping, depth, mesh, or cache replacements",
    }
    write_json(out / "diagnostic.json", report)
    device = resolve_device(args.device)
    torch.set_num_threads(6)
    model = _load_geocalib_model(device)
    optimizer = model.model.optimizer
    report["native_optimizer_config"] = vars(optimizer.conf).copy()
    assert optimizer.num_steps == 30 and optimizer.conf.early_stop
    report["backend"] = {"tensor_device": str(device), "implicit_mps_fallback": False,
                         "native_explicit_cpu_stages": "Cholesky solve and uncertainty eigenvalues",
                         "cuda_tested": device.type == "cuda"}
    started = time.monotonic()
    try:
        for seed in args.seeds:
            optimizer.num_steps = optimizer.conf.num_steps = 30
            torch.manual_seed(seed)
            captured = {}

            def capture_input(module, inputs):
                captured["data"] = {k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                                    for k, v in inputs[0].items()}

            def capture_output(module, inputs, result):
                captured["K"] = array(result["camera"].K)
                captured["cost"] = array(result["final_cost"])
                captured["stop_at"] = array(result["stop_at"])

            before = optimizer.register_forward_pre_hook(capture_input)
            after = optimizer.register_forward_hook(capture_output)
            print(f"Seed {seed}: native 30-image forward on {device}", flush=True)
            prediction_started = time.monotonic()
            try:
                with torch.no_grad():
                    native = calibrate_shared_intrinsics(
                        model, [source / "inputs" / name for name in names], device=device)
            finally:
                before.remove()
                after.remove()
            prediction_seconds = time.monotonic() - prediction_started
            scales = np.diag(native["K"])[:2] / np.diag(captured["K"][0])[:2]
            identity = field_identity(captured["data"])
            baseline, replay_K = replay(optimizer, captured["data"], 30, scales,
                                       out / f"seed-{seed}-30-trace.json")
            np.testing.assert_allclose(replay_K, captured["K"], rtol=0, atol=1e-5)
            np.testing.assert_allclose(baseline["final_cost_per_view"], captured["cost"], rtol=0, atol=1e-10)
            high, _ = replay(optimizer, captured["data"], args.limit, scales,
                             out / f"seed-{seed}-{args.limit}-trace.json")
            baseline_trace = json.loads((out / f"seed-{seed}-30-trace.json").read_text())
            higher_trace = json.loads((out / f"seed-{seed}-{args.limit}-trace.json").read_text())
            assert baseline_trace == higher_trace[:len(baseline_trace)], "Changed paired trajectory"
            assert field_identity(captured["data"]) == identity, "Optimizer inputs mutated"
            focal_change = np.array(high["focal_pixels"]) / baseline["focal_pixels"] - 1
            pair = {"seed": seed, "prediction_seconds": prediction_seconds,
                    "native_K": native["K"].tolist(), "field_identity": identity,
                    "native_entrypoint_replay_max_K_error": float(np.max(abs(replay_K - captured["K"]))),
                    "identical_trajectory_prefix": True,
                    "baseline": baseline, "higher_limit": high,
                    "focal_change_percent": (100 * focal_change).tolist(),
                    "cost_reduction_percent": 100 * (1 - high["final_mean_cost"] / baseline["final_mean_cost"]),
                    "higher_vs_saved_focal_change_percent":
                        (100 * (np.array(high["focal_pixels"]) / np.diag(original_K)[:2] - 1)).tolist()}
            report["pairs"].append(pair)
            write_json(out / "diagnostic.json", report)
            print(json.dumps({k: pair[k] for k in ("seed", "focal_change_percent", "cost_reduction_percent")}), flush=True)
            del captured
    finally:
        _release_geocalib_model(model)
    assert all(sha256(Path(p)) == digest for p, digest in source_files.items())
    assert all(sha256(source / "inputs" / row["name"]) == row["sha256"] for row in images)
    report.update(status="completed", seconds=time.monotonic() - started,
                  completed_utc=datetime.now(timezone.utc).isoformat(),
                  source_cache_and_selected_images_unchanged=True)
    write_json(out / "diagnostic.json", report)
    print(f"Completed: {out / 'diagnostic.json'}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    cli.add_argument("--limit", type=int, default=300)
    cli.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    logging.basicConfig(level=logging.INFO)
    check(cli.parse_args())
