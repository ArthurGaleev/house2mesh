"""Exercise native full RoMaV2 keyframing and high-resolution tracking on real inputs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from house2mesh.inputs import sha256, write_json
from vidmap.frontend.image_dataset import ImageDatasetOptions
from vidmap.frontend.models.romav2 import RoMaV2Model, romav2_cache_identity
from vidmap.frontend.options.matching import RoMaV2Options
from vidmap.frontend.video_images import RomaVideoImageDataset
from vidmap.utils.device import resolve_device


def check(run, requested):
    device = resolve_device(requested)
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    rows = json.loads((run / "frame_map.json").read_text())[:2]
    names = [row["image"].removeprefix("inputs/") for row in rows]
    options = RoMaV2Options(compile=False)
    started = time.monotonic()
    model = RoMaV2Model(options, device).eval().to(device)
    assert {p.device.type for p in model.parameters()} == {device.type}
    keyframes = RomaVideoImageDataset(run / "inputs", ImageDatasetOptions(
        resize_to_shape=(560, 560), interpolation="torch_bicubic"), names)
    first, second = keyframes[0], keyframes[1]
    low = model.match_lowres_batch(first["image"][None], second["image"][None],
        names_a=names[:1], names_b=names[1:], output_size=tuple(first["original_size"]),
        batch_size=8, coarse_only=False)
    results = {"keyframing": low}
    highres = RomaVideoImageDataset(run / "inputs", ImageDatasetOptions(
        resize_max=1200, resize_force=True, interpolation="cv2_area"), names)
    lowres = RomaVideoImageDataset(run / "inputs", ImageDatasetOptions(
        resize_to_shape=(560, 560), interpolation="cv2_area"), names)
    highres.normalize = lowres.normalize = False
    results["tracking"] = model.match_highres_pair(
        lowres[0]["image"][None], lowres[1]["image"][None],
        highres[0]["image"][None], highres[1]["image"][None],
        names=names, retained_names=names, lowres_resolution=560, return_covariance=True)
    stages = {}
    for name, result in results.items():
        for field in ("matches", "certainty", "covariance"):
            value = getattr(result, field)
            if value is not None and not np.isfinite(value.detach().float().cpu().numpy()).all():
                raise RuntimeError(f"Nonfinite {name} {field}")
        stages[name] = {"shape": list(result.matches.shape), "finite": True,
                        "pixels_above_0_05_certainty": int((result.certainty > .05).sum().item())}
        if not stages[name]["pixels_above_0_05_certainty"]:
            raise RuntimeError(f"No confident {name} correspondences on the real pair")
    report = {"device": str(device), "torch": torch.__version__, "matcher": romav2_cache_identity(options),
              "images": [row["original"] for row in rows], "stages": stages,
              "keyframe_batch_size": 8, "coarse_only": False, "tracking_long_edge": 1200,
              "implicit_mps_fallback": False, "seconds": round(time.monotonic() - started, 3),
              "scope": "Backend execution on one real pair, not a reconstruction-quality measurement",
              "source_sha256": sha256(Path(__file__))}
    write_json(run / "matcher_backend_check.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    args = cli.parse_args()
    check(args.run.resolve(), args.device)
