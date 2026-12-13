"""Terminal progress for House2Mesh. Can also follow a workflow from a second pane."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time


def duration(seconds):
    if seconds is None:
        return "--:--:--"
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def summary(record):
    rows = record["steps"]
    width = max(5, *(len(row["id"]) for row in rows))
    lines = [f"{'Stage':<{width}}  Status     Elapsed"]
    for row in rows:
        lines.append(f"{row['id']:<{width}}  {row['status']:<9}  {duration(row.get('elapsed_seconds'))}")
    lines.append(f"Total elapsed  {duration(record['elapsed_seconds'])}  ({record['status']})")
    return "\n" + "\n".join(lines) + "\n"


def stage_info(out, row):
    """A native stage can be preparing its inputs before run.json exists."""
    try:
        path = out / row["output"] / "run.json"
        if not path.resolve().is_relative_to(out) or not path.is_file():
            return {}
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, RuntimeError):
        return {}


def status_line(rows, index, phase, stage_seconds, elapsed):
    # Equal slots indicate stage order only. Stage costs differ by pipeline and input.
    count = len(rows)
    bar = "[" + "#" * index + ">" + "-" * (count - index - 1) + "] "
    name = rows[index]["id"]
    if isinstance(phase, str) and phase.isidentifier() and phase not in (name, "completed"):
        name += "/" + phase
    lead = f"{index + 1}/{count} "
    clocks = f"  stage {duration(stage_seconds)}  total {duration(elapsed)}"
    width = shutil.get_terminal_size().columns - 1
    if len(bar + lead + name + clocks) > width:
        bar = ""
    if len(lead + name + clocks) > width:
        clocks = f"  total {duration(elapsed)}"
    space = max(0, width - len(bar + lead + clocks))
    return (bar + lead + name[:space] + clocks)[:width]


def interactive():
    return sys.stdout.isatty() and os.environ.get("TERM") != "dumb"


class LiveProgress:
    """Refresh one terminal line even when the child is silent. Never animate logs."""

    def __init__(self, out, record, index, started):
        self.out, self.record, self.index = out, record, index
        self.started = started
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.line = ""

    def __enter__(self):
        if interactive():
            self.draw()
            self.thread = threading.Thread(target=self.refresh, daemon=True)
            self.thread.start()
        return self

    def refresh(self):
        while not self.stop.wait(1):
            self.draw()

    def draw(self):
        rows = self.record["steps"]
        row = rows[self.index]
        phase = stage_info(self.out, row).get("stage")
        seconds = time.monotonic() - self.started
        line = status_line(rows, self.index, phase, row.get("elapsed_seconds", 0) + seconds,
                           self.record.get("elapsed_seconds", 0) + seconds)
        with self.lock:
            self.line = line
            print("\r\033[K" + line, end="", flush=True)

    def echo(self, text):
        with self.lock:
            if self.line:
                text = "\r\033[K" + text + ("" if text.endswith("\n") else "\n") + self.line
            print(text, end="", flush=True)

    def __exit__(self, *exc):
        if self.thread:
            self.stop.set()
            self.thread.join()
            print("\r\033[K", end="", flush=True)


def snapshot(out):
    """Return a read-only progress line or final table, including for older workflows."""
    record = json.loads((out / "workflow.json").read_text())
    rows = record["steps"]
    if not rows:
        raise ValueError("No workflow stages")
    now = datetime.now(timezone.utc).isoformat()

    def elapsed(start, end):
        if not start or not end:
            return None
        return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()

    for index, row in enumerate(rows):
        if row["status"] == "running":
            info = stage_info(out, row)
            delta = elapsed(row.get("active_since_utc"), now)
            if delta is None:  # Earlier runners only timestamped their native stages.
                stage = elapsed(info.get("started_utc"), now)
                total = elapsed(record["started_utc"], now)
            else:
                stage = row.get("elapsed_seconds", 0) + delta
                total = record["elapsed_seconds"] + delta
            return status_line(rows, index, info.get("stage"), stage, total), True

    if record["status"] == "running":
        return "Starting next stage", True
    if "elapsed_seconds" not in record:
        for row in rows:
            info = stage_info(out, row)
            row["elapsed_seconds"] = elapsed(info.get("started_utc"), info.get("finished_utc"))
        end = info.get("finished_utc") if record["status"] == "completed" else None
        record["elapsed_seconds"] = elapsed(record["started_utc"], end)
    return summary(record), False


def main():
    parser = argparse.ArgumentParser(description="Follow a run in a terminal or print a single status when piped.")
    parser.add_argument("out", type=Path, help="Directory containing workflow.json")
    out = parser.parse_args().out.resolve()
    try:
        while True:
            text, running = snapshot(out)
            if not running or not interactive():
                print(text.rstrip())
                return
            print("\r\033[K" + text, end="", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read workflow in {out} ({exc})")


if __name__ == "__main__":
    main()
