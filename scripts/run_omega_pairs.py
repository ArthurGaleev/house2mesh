"""One resumable full-Ω pair worker, on one explicit GPU (or MPS/CPU)."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from house2mesh.inputs import sha256, json_digest, write_json
from house2mesh.omega_sparse import load_model, match_pair, save_pair, check_pair
from house2mesh.omega_checkpoint import worker_control


def run(args):
    with worker_control(args.out, args.worker_index) as stop:
        if stop.requested():
            print("STOP exists; remove it only when manually resuming this worker.", flush=True)
            return
        try:
            _run(args, stop)
        except BaseException as exc:
            failure = {"error": f"{type(exc).__name__}: {exc}", "device": args.device, "precision": args.precision}
            write_json(args.out / f"failure-{args.worker_index}.json", failure)
            raise


def _run(args, stop):
    job_root, out = args.job.resolve(), args.out.resolve()
    job = json.loads((job_root / "job.json").read_text())
    job_hash = json_digest(job)
    if json.loads((job_root / "identity.json").read_text())["job_sha256"] != job_hash:
        raise ValueError("Job manifest changed")
    if sha256(job_root / "observations.npz") != job["observations_sha256"]:
        raise ValueError("Observations changed")
    pairs = job["pairs"]
    chosen = list(range(len(pairs))) if args.selection == "all" else job[args.selection]
    if args.indices_file:
        chosen = json.loads(args.indices_file.read_text())
        if (not isinstance(chosen, list) or len(set(chosen)) != len(chosen)
                or any(type(k) is not int or not 0 <= k < len(pairs) for k in chosen)):
            raise ValueError("Invalid explicit pair selection")
    if args.limit is not None:
        chosen = chosen[args.start:args.start + args.limit]
    elif args.start:
        chosen = chosen[args.start:]
    chosen = chosen[args.worker_index::args.workers]
    request = {"job_sha256": job_hash, "indices": chosen, "device": args.device,
               "precision": args.precision, "worker": args.worker_index, "workers": args.workers}
    request_path = out / f"request-{args.worker_index}.json"
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError("Worker request changed; use a separate output for another selection")
    write_json(request_path, request)
    used = sorted({i for k in chosen for i in pairs[k]})
    for i in used:
        row = job["images"][i]
        if sha256(job_root / row["path"]) != row["sha256"]:
            raise ValueError("Image identity changed: " + row["name"])
    with np.load(job_root / "observations.npz", allow_pickle=False) as file:
        points = {i: file[str(i)] for i in used}
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model, model_identity = load_model(args.device, args.precision)
    model_identity["worker_source_sha256"] = sha256(Path(__file__))
    model_identity["cuda_allocator_config"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF","") if args.device.startswith("cuda") else None
    identity_file = out / f"model-{args.worker_index}.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != model_identity:
        raise ValueError("Worker model/runtime changed")
    write_json(identity_file, model_identity)
    (out / f"failure-{args.worker_index}.json").unlink(missing_ok=True)
    write_json(out / f"ready-{args.worker_index}.json", {"ready": True, "device": args.device})
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    computed, reused, timings = [], [], []
    completion = {"job_sha256": job_hash, "model_identity": model_identity, "selection": args.selection,
                  "worker": args.worker_index, "workers": args.workers, "requested": len(chosen),
                  "requested_indices": chosen, "pairs": {}, "complete": False, "status": "running"}
    progress_path = out / f"worker-{args.worker_index}.json"
    audit = {"calls": {}, "dtypes": {}, "backbone_input_shapes": []}
    handles = []
    def called(name):
        def hook(module, inputs, output):
            audit["calls"][name] = audit["calls"].get(name, 0) + 1
            if isinstance(output, torch.Tensor):
                audit["dtypes"][name] = str(output.dtype)
        return hook
    handles.append(model.matcher.register_forward_hook(called("matcher")))
    handles.append(model.matcher.global_refiner[0].attn.qkv.register_forward_hook(called("matcher_qkv")))
    handles.append(model.refiner_features.layers[0].register_forward_hook(called("fine_features_conv")))
    handles.append(model.matcher.vggt.aggregator.register_forward_pre_hook(
        lambda module, inputs: audit["backbone_input_shapes"].append(list(inputs[0].shape))))
    for name, refiner in model.refiners.items():
        handles.append(refiner.register_forward_hook(called("refiner_" + name)))
        handles.append(refiner.block1.conv_depthwise.register_forward_hook(called("refiner_conv_" + name)))
    for k in chosen:
        if stop.requested() or time.monotonic() - started > args.deadline_seconds:
            break
        i,j = pairs[k]
        pair_identity = {"job_sha256": job_hash, "model": model_identity, "pair": [i,j]}
        path = out / "pairs" / f"{i:06d}_{j:06d}.npz"
        if path.exists():
            values = check_pair(path, pair_identity, len(points[i]), len(points[j]))
            reused.append(k)
        else:
            before = time.monotonic()
            a,b = job["images"][i], job["images"][j]
            values = match_pair(model, job_root / a["path"], job_root / b["path"], points[i], points[j],
                                a["size_hw"], b["size_hw"], **{k: job["matching"][k] for k in ("max_dist", "cert_th")})
            if handles:
                for handle in handles:
                    handle.remove()
                handles.clear()
                if audit["calls"].get("matcher") != 1 or audit["backbone_input_shapes"] != [[1,2,3,800,800]]:
                    raise ValueError("Incomplete Omega backbone/matcher execution")
                if any(audit["calls"].get("refiner_" + name) != 4 for name in model.refiners):
                    raise ValueError("Incomplete bidirectional two-resolution refinement")
                write_json(out / f"execution-audit-{args.worker_index}.json", audit)
            save_pair(path, values, pair_identity)
            with path.open("rb") as saved:
                os.fsync(saved.fileno())
            check_pair(path, pair_identity, len(points[i]), len(points[j]))
            timings.append(time.monotonic() - before)
            computed.append(k)
        completion["pairs"][str(k)] = {"path": str(path.relative_to(out)), "sha256": sha256(path),
                                         "matches": len(values["matches"]), "bytes": path.stat().st_size}
        if len(completion["pairs"]) % 10 == 0 or len(completion["pairs"]) == 1:
            completion.update(computed=len(computed), reused=len(reused), elapsed_seconds=time.monotonic()-started,
                              pair_seconds_mean=float(np.mean(timings)) if timings else None)
            write_json(progress_path, completion)
            print(f"worker={args.worker_index} pairs={len(completion['pairs'])}/{len(chosen)} matches={len(values['matches'])} mean_s={completion['pair_seconds_mean']}", flush=True)
    for handle in handles:
        handle.remove()
    completion.update(complete=len(completion["pairs"]) == len(chosen), computed=len(computed), reused=len(reused),
                      elapsed_seconds=time.monotonic()-started, pair_seconds_mean=float(np.mean(timings)) if timings else None,
                      pair_seconds_quantiles=np.percentile(timings,[5,50,95]).tolist() if timings else [],
                      peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device.startswith("cuda") else None)
    completion["status"] = "complete" if completion["complete"] else "stopped"
    completion["stop_reason"] = None if completion["complete"] else (stop.reason or "deadline")
    write_json(progress_path, completion)
    print(json.dumps({k:v for k,v in completion.items() if k not in ("pairs", "model_identity", "requested_indices")}), flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", required=True)
    cli.add_argument("--precision", choices=("native","fp32","fp16","bf16"), required=True)
    cli.add_argument("--selection", choices=("pilot","reference","all"), default="pilot")
    cli.add_argument("--indices-file", type=Path, help="Explicit remaining pair indices, selected by the local coordinator")
    cli.add_argument("--worker-index", type=int, default=0)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--deadline-seconds", type=float, default=36000)
    args=cli.parse_args()
    if not 0 <= args.worker_index < args.workers or args.start < 0 or (args.limit is not None and args.limit < 1):
        cli.error("Invalid shard")
    run(args)
