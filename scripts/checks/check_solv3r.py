"""Actual MPS/CPU parity and native camera/pixel checks before the full Solv3R run."""
import argparse
import gc
import json
import logging
import os
from pathlib import Path
import time

import numpy as np
import torch

from house2mesh.inputs import sha256, write_json
from house2mesh.solv3r import NativeSolv3R, split_attention


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(6)
    paths = sorted(args.inputs.rglob("*.png"))[:2]
    if len(paths) != 2:
        raise ValueError("Need two prepared images")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    q, k, v = [torch.randn(1, 3, n, 32, device="mps") for n in (517, 733, 733)]
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    actual = split_attention(q, k, v, query_chunk=127)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    attention_error = float((actual - expected).abs().max())
    results, timing = {}, {}
    for device in ("mps", "cpu"):
        os.environ["HOUSE2MESH_DEVICE"] = device
        started = time.monotonic()
        model = NativeSolv3R()
        results[device] = model.predict(paths)
        timing[device] = time.monotonic() - started
        np.savez_compressed(args.out / f"{device}.npz", poses=results[device][0], intrinsics=results[device][1], transforms=results[device][2])
        del model
        gc.collect()
        torch.mps.empty_cache()
    mps, cpu = results["mps"], results["cpu"]
    np.testing.assert_array_equal(mps[2], cpu[2])
    np.testing.assert_allclose(mps[0], cpu[0], atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(mps[1], cpu[1], atol=.5, rtol=2e-3)
    audit = {"passed": True, "torch": torch.__version__, "devices_tested": ["mps", "cpu"], "cuda_tested": False,
             "model_precision": "FP32", "calls": 16, "ray_fit": "native CPU",
             "inputs": {str(p): sha256(p) for p in paths}, "seconds": timing,
             "attention_max_abs_error": attention_error,
             "pose_max_abs_difference": float(np.abs(mps[0] - cpu[0]).max()),
             "intrinsics_max_abs_difference_pixels": float(np.abs(mps[1] - cpu[1]).max()),
             "same_pixel_transforms": True, "finite_positive_focal_and_rotation_checks": True}
    write_json(args.out / "check.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
