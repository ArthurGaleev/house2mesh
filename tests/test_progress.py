"""Exercise the terminal, log and read-only views without running a reconstruction."""
import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from house2mesh import progress, workflow
from house2mesh.recipes import RUNTIMES


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "results"
        self.photos = self.root / "photos"
        self.photos.mkdir()
        self.manifest = self.out / "workflow.json"
        self.log = self.out / "logs/live.log"
        launcher = "reconstruct-vidmap"
        python = self.root / RUNTIMES[launcher]
        python.parent.mkdir(parents=True)
        python.touch()
        self.plan = [{"id": name, "launcher": launcher, "output": name,
                      "command": [sys.executable, "-c", f"print('output from {name}')"]}
                     for name in ("vidmap", "mesh")]

    def execute(self, resume=False):
        return workflow.execute({"id": "test"}, self.plan, self.photos, self.out, {},
                                resume=resume, root=self.root)

    def test_redirected_logs_preserve_child_output_and_summary(self):
        with contextlib.redirect_stdout(io.StringIO()) as screen:
            self.assertEqual(self.execute(), 0)
        text = self.log.read_text()
        self.assertEqual(text, screen.getvalue())
        self.assertNotIn("\x1b", text)
        self.assertIn("[1/2] Starting vidmap", text)
        self.assertIn("output from vidmap\n", text)
        self.assertIn("output from mesh\n", text)
        self.assertIn("Total elapsed", text)
        record = json.loads(self.manifest.read_text())
        self.assertTrue(record["finished_utc"])
        self.assertTrue(text.endswith(progress.summary(record)))
        self.assertGreater(record["elapsed_seconds"], 0)
        self.assertEqual(progress.snapshot(self.out), (progress.summary(record), False))

    def test_failure_and_manual_resume_count_work_without_the_gap(self):
        clock = 10.0
        attempts = iter([(65, 0), (7, 9), (2, 0), (3600, 0)])

        def stage(*args, **kwargs):
            nonlocal clock
            seconds, code = next(attempts)
            clock += seconds
            return code

        with patch.object(workflow, "time") as timer, patch.object(workflow, "stream_command", stage), \
             contextlib.redirect_stdout(io.StringIO()) as screen:
            timer.monotonic.side_effect = lambda: clock
            with self.assertRaisesRegex(RuntimeError, "exited 9"):
                self.execute()
            failed = json.loads(self.manifest.read_text())
            self.assertEqual(failed["elapsed_seconds"], 72)
            self.assertIn("00:01:12  (failed)", screen.getvalue())
            clock += 86400
            self.execute(resume=True)
        saved = json.loads(self.manifest.read_text())
        self.assertEqual(saved["started_utc"], failed["started_utc"])
        self.assertEqual(saved["steps"][1]["started_utc"], failed["steps"][1]["started_utc"])
        self.assertNotIn("active_since_utc", saved["steps"][1])
        self.assertEqual([r["elapsed_seconds"] for r in saved["steps"]], [67, 3607])
        self.assertEqual(saved["elapsed_seconds"], 3674)
        self.assertIn("01:01:14  (completed)", screen.getvalue())
        self.assertEqual(self.log.read_text().count("Total elapsed"), 2)

    def test_terminal_redraws_during_silence_and_clears_after_interrupt(self):
        record = {"steps": self.plan, "elapsed_seconds": 60}
        directory = self.out / "vidmap"
        directory.mkdir(parents=True)
        (directory / "run.json").write_text('{"stage":"frontend"}')
        with patch.object(progress, "interactive", return_value=True), \
             patch.object(shutil, "get_terminal_size", return_value=os.terminal_size((80, 24))), \
             patch.object(progress, "time") as timer, contextlib.redirect_stdout(io.StringIO()) as screen:
            timer.monotonic.return_value = 10
            with self.assertRaises(KeyboardInterrupt):
                with progress.LiveProgress(self.out, record, 0, started=5) as live:
                    live.echo("child output\n")
                    timer.monotonic.return_value = 15
                    live.draw()
                    raise KeyboardInterrupt
        self.assertFalse(live.thread.is_alive())
        self.assertIn("child output\n", screen.getvalue())
        self.assertIn("1/2 vidmap/frontend", screen.getvalue())
        self.assertIn("total 00:01:05", screen.getvalue())
        self.assertIn("total 00:01:10", screen.getvalue())
        self.assertTrue(screen.getvalue().endswith("\r\x1b[K"))

    def test_stage_order_and_time_without_forecasts(self):
        with patch.object(shutil, "get_terminal_size", return_value=os.terminal_size((90, 30))):
            line = progress.status_line(self.plan, 1, "matching", 92, 360001)
            self.assertEqual(line, "[#>] 2/2 mesh/matching  stage 00:01:32  total 100:00:01")
        with patch.object(shutil, "get_terminal_size", return_value=os.terminal_size((30, 30))):
            line = progress.status_line(self.plan, 1, "matching", 50, 91)
            self.assertLess(len(line), 30)
            self.assertIn("00:01:31", line)

    def test_watching_a_resumed_stage_uses_only_active_time(self):
        self.out.mkdir()
        row = self.plan[0]
        row.update(status="running", elapsed_seconds=20, started_utc="2026-01-01T12:00:00+00:00",
                   active_since_utc="2026-01-02T12:00:00+00:00")
        self.manifest.write_text(json.dumps({"steps": [row], "status": "running", "elapsed_seconds": 100}))
        with patch.object(progress, "datetime", wraps=datetime) as clock, \
             patch.object(shutil, "get_terminal_size", return_value=os.terminal_size((80, 24))):
            clock.now.return_value = datetime(2026, 1, 2, 12, 0, 3, tzinfo=timezone.utc)
            line, active = progress.snapshot(self.out)
        self.assertTrue(active)
        self.assertIn("stage 00:00:23  total 00:01:43", line)

    def test_follow_legacy_run_without_writing_or_guessing_missing_times(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        def stamp(seconds):
            return (start + timedelta(seconds=seconds)).isoformat()
        self.out.mkdir()
        record = {"started_utc": stamp(0), "steps": self.plan, "status": "running"}
        self.plan[0]["status"] = "completed"
        self.plan[1]["status"] = "running"
        self.manifest.write_text(json.dumps(record))
        self.assertTrue(progress.snapshot(self.out)[1])
        path = self.out / "mesh/run.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"started_utc": stamp(40), "finished_utc": stamp(75)}))
        self.plan[1]["status"] = record["status"] = "completed"
        self.manifest.write_text(json.dumps(record))
        before = self.manifest.read_bytes()
        text, running = progress.snapshot(self.out)
        self.assertFalse(running)
        self.assertIn("00:01:15", text)
        self.assertIn("00:00:35", text)
        self.assertIn("--:--:--", text)
        self.assertEqual(self.manifest.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
