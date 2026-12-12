"""Compatibility only: finite MPS inference, two chunks, SALAD and alignment."""
from pathlib import Path
import json
import argparse
import resource
import shutil
import time
import numpy as np
import torch
import yaml
from da3_streaming import DA3_Streaming

ROOT = Path(__file__).resolve().parents[2]
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--prepared", type=Path, required=True)
cli.add_argument("--out", type=Path, default=ROOT / ".work/da3-mps-probe")
args = cli.parse_args()
prepared = args.prepared.resolve()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
images = out / "images"
images.mkdir(exist_ok=True)
for source in sorted((prepared / "inputs").glob("*.jpg"))[:60]:
    shutil.copyfile(source, images / source.name)
config = yaml.safe_load((prepared / "config.yaml").read_text())
config["Model"].update(chunk_size=40, overlap=20, delete_temp_files=False)
(out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
torch.set_num_threads(6)
torch.manual_seed(42)
np.random.seed(42)
result = {"purpose": "MPS compatibility and resource probe, not a method comparison",
          "torch": torch.__version__, "mps_available": torch.backends.mps.is_available(),
          "implicit_cpu_fallback": False, "probe_frames": 60, "max_chunk_frames": 40}
started = time.monotonic()
try:
    assert torch.backends.mps.is_available()
    engine = DA3_Streaming(str(images), str(out), config)
    small = engine.model.inference([str(p) for p in sorted(images.glob("*.jpg"))[:4]])
    result["small_inference_finite"] = all(np.isfinite(getattr(small, k)).all() for k in ("depth", "conf", "intrinsics", "extrinsics"))
    assert result["small_inference_finite"]
    del small
    torch.mps.empty_cache()
    engine.run()
    poses = np.loadtxt(out / "camera_poses.txt").reshape(-1, 4, 4)
    result.update(status="passed", camera_count=len(poses), finite_poses=bool(np.isfinite(poses).all()),
                  max_rotation_error=float(np.max(np.abs(poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3] - np.eye(3)))),
                  depth_files=len(list((out / "results_output").glob("*.npz"))),
                  loop_constraints=len(engine.loop_sim3_list),
                  mps_driver_bytes=torch.mps.driver_allocated_memory())
    assert result["finite_poses"] and result["camera_count"] == result["depth_files"] == 60
except BaseException as exc:
    result.update(status="failed", error=repr(exc))
    raise
finally:
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    result["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (out / "compatibility.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
