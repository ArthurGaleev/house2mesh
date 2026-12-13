"""Run stages under one workflow lock and validate checkpoint identity on resume."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import time

from .assets import ROOT, models_root
from .progress import LiveProgress, duration, summary
from .recipes import RUNTIMES


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="." + path.name,
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def source_identity(root):
    files = [*root.glob("house2mesh/*.py"), *root.glob("scripts/**/*.py"), *root.glob("scripts/**/*.sh"),
             *root.glob("runtime/**/*.json"), *root.glob("runtime/**/*.toml"), *root.glob("runtime/**/*.lock"),
             *root.glob("runtime/**/*.txt"), *root.glob("runtime/**/*.patch"),
             root / "pixi.lock", root / "pixi.toml", root / "pyproject.toml", root / "h2m"]
    return {str(p.relative_to(root)): file_hash(p) for p in sorted(set(files)) if p.is_file()}


def source_commit(root):
    if not (root / ".git").exists():
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def pinned_revisions(root):
    """Record declared upstream revisions separately from stage runtime checks."""
    pins = {}

    def visit(name, obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.endswith("revision") and isinstance(value, str):
                    pins[name + "/" + key] = value
                else:
                    visit(name + "/" + key, value)

    for path in sorted(root.glob("runtime/*/*.json")):
        visit(path.relative_to(root).as_posix(), json.loads(path.read_text()))
    return pins


def stage_artifacts(out, step):
    directory = out / step["output"]
    names = ("run.json", "primary.glb", "camera_export_check.json", "completion_check.json", "import.json")
    return [str((directory / name).relative_to(out)) for name in names if (directory / name).is_file()]


def echo(text):
    print(text, end="", flush=True)


def emit(log, text, display=echo):
    log.write(text)
    log.flush()
    display(text)


def stream_command(command, log, root, *, display=echo):
    process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", start_new_session=True)
    try:
        for line in process.stdout:
            emit(log, line, display)
        return process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
        # A stage may log while checkpointing. Drain the pipe instead of waiting
        # with a full pipe, which can deadlock an otherwise clean interruption.
        remaining, _ = process.communicate()
        if remaining:
            emit(log, remaining, display)
        raise
    finally:
        process.stdout.close()


def stage_command(step, out, resume):
    command = list(step["command"])
    if resume and (out / step["output"] / "run.json").is_file():
        command.append("--resume")
    return command


def run_stage(root, out, record, index, command, log):
    rows = record["steps"]
    row = rows[index]
    row.pop("exit_code", None)
    row.pop("finished_utc", None)
    active_since = datetime.now(timezone.utc).isoformat()
    row.setdefault("started_utc", active_since)
    row.update(status="running", active_since_utc=active_since)
    started = time.monotonic()
    try:
        write_json(out / "workflow.json", record)
        emit(log, f"\n[{index + 1}/{len(rows)}] Starting {row['id']}  |  elapsed {duration(record['elapsed_seconds'])}\n"
                  f"{shlex.join(command)}\n")
        with LiveProgress(out, record, index, started) as progress:
            code = stream_command(command, log, root, display=progress.echo)
        row.update(exit_code=code, artifacts=stage_artifacts(out, row))
        if code:
            raise RuntimeError(f"Stage {row['id']} exited {code}. See {out / 'logs/live.log'}")
        row["status"] = "completed"
    finally:
        # A resume rechecks earlier stages. Retain their measured time, excluding downtime.
        row["elapsed_seconds"] = round(row.get("elapsed_seconds", 0) + (time.monotonic() - started), 3)
        row["finished_utc"] = datetime.now(timezone.utc).isoformat()
        row.pop("active_since_utc")
    emit(log, f"\n[{index + 1}/{len(rows)}] Finished {row['id']} in {duration(row['elapsed_seconds'])}\n")


def execute(recipe, plan, photos, out, inputs, resume=False, root=ROOT, *, settings=None):
    photos, out, root = Path(photos).resolve(), Path(out).resolve(), Path(root).resolve()
    inputs = {key: Path(value).resolve() for key, value in inputs.items()}
    if resume and any(step["launcher"] == "reconstruct" for step in plan):
        raise ValueError("The classical runner has no resume mode; retain its result and use a new output for a rerun")
    if not photos.is_dir() or any(not value.exists() for value in inputs.values()):
        raise ValueError("Photos and declared input paths must exist")
    if out == photos or photos.is_relative_to(out) or out.is_relative_to(photos):
        raise ValueError("Output must not overlap the original photo directory")
    for step in plan:
        runtime = root / RUNTIMES[step["launcher"]]
        if not runtime.is_file():
            raise ValueError(f"Missing {runtime.relative_to(root)}. Run './h2m setup' or see configs/README.md for optional methods.")
    if not resume and out.exists() and any(out.iterdir()):
        raise ValueError("Output is not empty; use a new run or explicitly --resume")
    if resume and not (out / "workflow.json").is_file():
        raise ValueError("No workflow.json; resume legacy runs with their original launcher")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".workflow.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process owns this workflow") from None
        config = settings if settings is not None else recipe
        config_path = out / "config.json"
        identity = {"recipe": recipe, "plan": plan, "photos": str(photos), "config_sha256": digest(config),
                    "inputs": {k: str(v) for k, v in inputs.items()}, "source": source_identity(root),
                    "models_root": str(models_root())}
        manifest = out / "workflow.json"
        if resume:
            record = json.loads(manifest.read_text())
            if record.get("identity_sha256") != digest(identity) or json.loads(config_path.read_text()) != config:
                raise ValueError("Recipe, paths, backend or source changed; do not mix a resumed experiment")
        else:
            # Recheck under ownership: two fresh invocations must not race.
            if manifest.exists():
                raise ValueError("Workflow already exists; use --resume")
            record = {"schema_version": 1, "id": recipe["id"], "identity_sha256": digest(identity),
                      "source_commit": source_commit(root), "pinned_revisions": pinned_revisions(root),
                      "identity": identity, "started_utc": datetime.now(timezone.utc).isoformat(),
                      "steps": [{**step, "status": "pending"} for step in plan]}
            write_json(config_path, config)
        logs = out / "logs"
        logs.mkdir(exist_ok=True)
        prior_seconds = record.setdefault("elapsed_seconds", 0)
        started = time.monotonic()
        record.pop("finished_utc", None)
        record.pop("error", None)
        record["status"] = "running"

        def elapsed():
            return round(prior_seconds + (time.monotonic() - started), 3)

        def interrupted(signum, frame):
            raise KeyboardInterrupt

        with (logs / "live.log").open("a", encoding="utf-8") as log:
            previous_term = signal.signal(signal.SIGTERM, interrupted)
            try:
                for index, step in enumerate(plan):
                    command = stage_command(step, out, resume)
                    run_stage(root, out, record, index, command, log)
                    record["elapsed_seconds"] = elapsed()
                    write_json(manifest, record)
                record["status"] = "completed"
            except BaseException as exc:
                record["status"] = "stopped" if isinstance(exc, KeyboardInterrupt) else "failed"
                record["error"] = str(exc) or type(exc).__name__
                for row in record["steps"]:
                    if row["status"] == "running":
                        row["status"] = record["status"]
                raise
            finally:
                signal.signal(signal.SIGTERM, previous_term)
                record.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=elapsed())
                write_json(manifest, record)
                emit(log, summary(record))
    return 0
