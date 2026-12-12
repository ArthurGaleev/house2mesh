"""Exclusive pair-worker ownership and cooperative, pair-boundary stopping."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal

from .inputs import write_json


class StopRequest:
    def __init__(self, out):
        self.path = Path(out) / "STOP"
        self.reason = None

    def receive(self, signum, frame):
        self.reason = signal.Signals(signum).name
        print(f"Stop requested ({self.reason}); saving the current pair before exit.", flush=True)

    def requested(self):
        if self.path.exists():
            self.reason = self.reason or "STOP file"
        return self.reason is not None


@contextmanager
def worker_control(out, worker_index):
    """A killed process releases the lock; a STOP file persists until manual resume."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"worker-{worker_index}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This output worker is already running") from exc
        stop = StopRequest(out)
        handlers = {s: signal.signal(s, stop.receive) for s in (signal.SIGINT, signal.SIGTERM)}
        write_json(out / f"process-{worker_index}.json", {
            "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
            "stop_file": str(stop.path.resolve()),
        })
        try:
            yield stop
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            fcntl.flock(lock, fcntl.LOCK_UN)
