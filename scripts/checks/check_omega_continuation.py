"""Check the saved, identity-bound Mac continuation before restarting it."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from house2mesh.inputs import json_digest, sha256, write_json
from house2mesh.omega_import import collect
from house2mesh.omega_sparse import check_pair

ROOT = Path(__file__).resolve().parents[2]


def result_directories(run):
    saved = json.loads((run / "saved-kaggle.json").read_text())
    directories = []
    for row in saved["source_manifests"]:
        path = Path(row["manifest"])
        if sha256(path) != row["sha256"]:
            raise ValueError("Saved CUDA manifest changed: " + str(path))
        if path.parent not in directories:
            directories.append(path.parent)
    return [*directories, run / "results"]


def check(run, receipt):
    run = run.resolve()
    started = time.monotonic()
    with (run / "results/worker-0.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = json.loads((run / "run.json").read_text())
        for name, digest in record["source"]["files_sha256"].items():
            if sha256(ROOT / name) != digest:
                raise ValueError("Pinned matching source changed: " + name)
        if sha256(run / "remaining-indices.json") != record["remaining_indices_sha256"]:
            raise ValueError("Saved continuation selection changed")
        job, digest, model, found, sources = collect(
            run / "job", result_directories(run), backend_audit=run / "backend-audit.json")
        if json.loads((run / "job/identity.json").read_text())["job_sha256"] != digest:
            raise ValueError("Job identity changed")
        for row in job["images"]:
            if sha256(run / "job" / row["path"]) != row["sha256"]:
                raise ValueError("Prepared matching image changed: " + row["name"])
        print(f"Pinned source, job, {len(job['images'])} images and manifest hashes pass.", flush=True)
        with np.load(run / "job/observations.npz", allow_pickle=False) as observations:
            for number, (index, (path, entry)) in enumerate(sorted(found.items()), 1):
                i, j = job["pairs"][index]
                values = check_pair(path, {"job_sha256": digest, "model": entry["model_identity"],
                                           "pair": [i, j]}, len(observations[str(i)]), len(observations[str(j)]))
                if len(values["matches"]) != entry["matches"] or path.stat().st_size != entry["bytes"]:
                    raise ValueError("Pair contents differ from its manifest")
                if number % 10000 == 0:
                    print(f"Validated {number}/{len(found)} pair files.", flush=True)
        worker_path = run / "results/worker-0.json"
        worker = json.loads(worker_path.read_text())
        listed = {run / "results" / row["path"] for row in worker["pairs"].values()}
        actual = set((run / "results/pairs").glob("*.npz"))
        if actual != listed:
            raise ValueError("Pair files and manifest differ; recover the worker manifest before continuation")
        partial = list((run / "results").rglob("*.partial"))
        failures = list((run / "results").glob("failure-*.json"))
        if partial or failures:
            raise ValueError("Inspect unfinished pair/failure files before restarting")
        remaining = sorted(set(range(len(job["pairs"]))) - set(found))
        selection = set(json.loads((run / "remaining-indices.json").read_text()))
        if not set(remaining) <= selection:
            raise ValueError("Remaining pairs are outside the saved continuation selection")
        report = {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
                  "job_sha256": digest, "source_files_unchanged": True,
                  "previous_worker_lock_free": True, "validated_pairs": len(found),
                  "mac_pairs": len(worker["pairs"]), "remaining_pairs": len(remaining),
                  "previous_status": worker["status"], "stop_reason": worker.get("stop_reason"),
                  "model_identity_sha256": json_digest(model), "source_manifests": sources,
                  "worker_manifest_sha256": sha256(worker_path),
                  "prior_mean_seconds": worker.get("pair_seconds_mean"),
                  "validation_seconds": round(time.monotonic() - started, 3)}
        receipt.parent.mkdir(parents=True, exist_ok=True)
        write_json(receipt, report)
        print(json.dumps({k: v for k, v in report.items() if k != "source_manifests"}), flush=True)
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(args.run, args.out)
