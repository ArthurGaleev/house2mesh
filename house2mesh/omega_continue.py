"""Finish one explicitly selected saved Ω worker, then expose its complete import."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal

from .workflow import stream_command
from .inputs import sha256, write_json
from scripts.checks.check_omega_continuation import check, result_directories

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    source, out = args.run.resolve(), args.out.resolve()
    saved = json.loads((source / "run.json").read_text())
    if args.device != saved["backend"]:
        raise ValueError("Saved matching cannot change backend during resume")
    identity = {"run": str(source), "device": args.device, "command": saved["command"],
                "job_sha256": saved["job_sha256"], "selection_sha256": saved["remaining_indices_sha256"],
                "source": {name: sha256(ROOT / name) for name in (
                    "house2mesh/omega_continue.py", "scripts/checks/check_omega_continuation.py", "scripts/stage.sh")}}
    if args.resume:
        report = json.loads((out / "run.json").read_text())
        if report["identity"] != identity:
            raise ValueError("Continuation source, paths or settings changed")
    else:
        if out.exists():
            raise ValueError("Use a new continuation output")
        out.mkdir(parents=True)
        report = {"method": "RoMa-Ω sparse continuation", "identity": identity,
                  "started_utc": datetime.now(timezone.utc).isoformat()}
    try:
        report.update(status="checking")
        write_json(out / "run.json", report)
        preflight = check(source, out / "checkpoint-check.json")
        report["initial_saved_pairs"] = preflight["validated_pairs"]
        report["remaining_at_start"] = preflight["remaining_pairs"]
        if preflight["remaining_pairs"]:
            # The owner explicitly selected this continuation; normal stops are never retried.
            (source / "results/STOP").unlink(missing_ok=True)
            report.update(status="running")
            write_json(out / "run.json", report)
            print(f"Resuming {preflight['remaining_pairs']} missing Ω pairs; verified completed files stay unchanged.", flush=True)
            with (source / "live.log").open("a") as log:
                code = stream_command(saved["command"], log, ROOT)
            if code:
                raise RuntimeError(f"Saved Ω worker exited {code}")
        final = check(source, out / "completion-check.json")
        if final["remaining_pairs"]:
            raise RuntimeError("Matching stopped before completion; resume manually. Refinement was not started.")
        request = {"schema": "keystone-omega-import-v1", "job": str(source / "job"),
                   "results": [str(path) for path in result_directories(source)],
                   "backend_audit": str(source / "backend-audit.json")}
        write_json(out / "import.json", request)
        report.update(status="completed", pairs=final["validated_pairs"],
                      import_request_sha256=sha256(out / "import.json"),
                      finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        report.update(status="stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=str(exc) or type(exc).__name__)
        write_json(out / "run.json", report)
        raise
    report.pop("error", None)
    write_json(out / "run.json", report)
    print("Complete matching is ready for Keystone:", out / "import.json", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run(args)
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
