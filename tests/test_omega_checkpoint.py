"""Interruption/recovery contracts without expensive neural inference."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from house2mesh.inputs import json_digest, sha256, write_json
from house2mesh.omega_checkpoint import worker_control

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_omega_pairs.py"
spec = importlib.util.spec_from_file_location("omega_pair_worker", SCRIPT)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def fake_model():
    matcher = torch.nn.Identity()
    matcher.global_refiner = [SimpleNamespace(attn=SimpleNamespace(qkv=torch.nn.Identity()))]
    matcher.vggt = SimpleNamespace(aggregator=torch.nn.Identity())
    refiners = {"1": torch.nn.Identity()}
    refiners["1"].block1 = SimpleNamespace(conv_depthwise=torch.nn.Identity())
    return SimpleNamespace(matcher=matcher, refiners=refiners,
                           refiner_features=SimpleNamespace(layers=[torch.nn.Identity()]))


class OmegaCheckpointTests(unittest.TestCase):
    def test_stop_resume_recovers_unmanifested_pairs_and_overwrites_only_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_root, out = root / "job", root / "results"
            job_root.mkdir()
            images = []
            for i in range(3):
                path = job_root / f"{i}.png"
                path.write_bytes(bytes([i]))
                images.append({"path": path.name, "name": path.name, "size_hw": [10,10], "sha256": sha256(path)})
            np.savez(job_root / "observations.npz", **{str(i): np.ones((2,2),np.float32) for i in range(3)})
            job = {"images": images, "pairs": [[0,1],[0,2],[1,2]], "observations_sha256": sha256(job_root / "observations.npz"),
                   "matching": {"max_dist": .005, "cert_th": .05}}
            write_json(job_root / "job.json", job)
            write_json(job_root / "identity.json", {"job_sha256": json_digest(job)})
            args = argparse.Namespace(job=job_root, out=out, device="cpu", precision="fp32", selection="all",
                                      indices_file=None, start=0, limit=None, workers=1, worker_index=0, deadline_seconds=100)
            calls = []
            def inference(model, *unused, **kwargs):
                calls.append(1)
                tensor = torch.zeros(1)
                model.matcher.vggt.aggregator(SimpleNamespace(shape=[1,2,3,800,800]))
                model.matcher.global_refiner[0].attn.qkv(tensor)
                model.matcher(tensor)
                for _ in range(4):
                    model.refiner_features.layers[0](tensor)
                    model.refiners["1"].block1.conv_depthwise(tensor)
                    model.refiners["1"](tensor)
                if len(calls) == 1:
                    (out / "STOP").touch()
                return {"warp_ab": np.zeros((2,2),np.float32), "warp_ba": np.zeros((2,2),np.float32),
                        "overlap_ab": np.ones((2,1),np.float32), "overlap_ba": np.ones((2,1),np.float32),
                        "matches": np.array([[0,0],[1,1]],np.uint32)}
            with patch.object(worker,"load_model",side_effect=lambda *a: (fake_model(), {"precision":"fp32"})), \
                    patch.object(worker,"match_pair",side_effect=inference):
                worker.run(args)
                progress = json.loads((out / "worker-0.json").read_text())
                self.assertEqual((progress["computed"],progress["status"],progress["stop_reason"]),(1,"stopped","STOP file"))
                first = out / "pairs/000000_000001.npz"
                original_hash = sha256(first)
                (out / "pairs/000000_000002.partial").write_bytes(b"interrupted write")
                worker.run(args)  # STOP remains until explicit resume.
                self.assertEqual(len(calls),1)
                (out / "STOP").unlink()
                worker.run(args)
                progress = json.loads((out / "worker-0.json").read_text())
                self.assertTrue(progress["complete"])
                self.assertEqual((progress["computed"],progress["reused"]),(2,1))
                self.assertEqual(sha256(first),original_hash)
                self.assertFalse(list((out / "pairs").glob("*.partial")))
                progress["pairs"].pop("2")  # Simulate a crash after atomic pair save, before manifest flush.
                write_json(out / "worker-0.json",progress)
                worker.run(args)
                recovered = json.loads((out / "worker-0.json").read_text())
                self.assertEqual((recovered["computed"],recovered["reused"]),(0,3))
                self.assertEqual(len(calls),3)
                args.start = 1
                with self.assertRaisesRegex(ValueError,"request changed"):
                    worker.run(args)

    def test_exclusive_lock_and_sigterm_are_cooperative(self):
        with tempfile.TemporaryDirectory() as directory:
            with worker_control(directory,0) as stop:
                with self.assertRaisesRegex(RuntimeError,"already running"):
                    with worker_control(directory,0):
                        self.fail("Two workers acquired one output")
                os.kill(os.getpid(),signal.SIGTERM)
                self.assertTrue(stop.requested())
                self.assertEqual(stop.reason,"SIGTERM")
            with worker_control(directory,0):
                pass  # Lock is released for resumption.


if __name__ == "__main__":
    unittest.main()
