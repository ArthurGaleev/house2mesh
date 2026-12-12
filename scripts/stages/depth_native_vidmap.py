"""Recover native VidMap priors and use its own depth-lift scale convention."""
import argparse
import json
from pathlib import Path

import h5py
import cv2
import numpy as np
from PIL import Image
import pycolmap

from house2mesh.inputs import sha256, write_json
from vidmap.depth_artifacts import load_depth_scales
from vidmap.visualization.playback.depth_lift import DepthLiftReader
from vidmap.utils.image_sampling import sample_at_keypoints

ROOT = Path(__file__).resolve().parents[2]


def export(run, device):
    rows = json.loads((run / "optimized_cameras.json").read_text())["cameras"]
    cache = run / "vidmap"
    rec = pycolmap.Reconstruction(run / "vidmap/rec")
    optimized_scales = load_depth_scales(run / "vidmap")
    if any(row["image_id"] not in optimized_scales for row in rows):
        raise RuntimeError("Native fusion requires saved final optimized depth scales for every registered image")
    reader = DepthLiftReader(cache / "full_depth_maps.h5", run / "vidmap/mapper_inputs/depth_maps.h5",
                            rec, run / "inputs", scale_by_image_id=optimized_scales)
    target = run / "depth"
    target.mkdir(exist_ok=True)
    audits, checks = [], []
    # Read only after the native writer has closed and certified its full cache.
    with h5py.File(cache / "full_depth_maps.h5", "r") as full:
        for i, row in enumerate(rows):
            group = full[row["name"]]
            raw = group["depth"][:].astype(np.float64)
            valid = group["valid"][:].astype(bool)
            confidence = group["conf"][:]
            h, w = raw.shape
            ow, oh = int(group.attrs["original_width"]), int(group.attrs["original_height"])
            if (ow, oh) != (row["width"], row["height"]) or confidence.shape != raw.shape:
                raise ValueError("Native depth raster and camera dimensions differ")
            if not np.isfinite(confidence).all():
                raise ValueError("Nonfinite native confidence")
            native_image = rec.images[row["image_id"]]
            scale = reader._reconstruction_scale(native_image)
            depth = np.where(valid, raw * scale, 0.)
            # Match native DepthLiftReader exactly: grid x maps to x * ow / w
            # in its COLMAP camera. Do not add the conditioned-API half-pixel shift.
            k = np.diag([w / ow, h / oh, 1.]) @ np.asarray(row["intrinsics_colmap"])
            ext = np.asarray(row["world_to_camera"])
            rgb = np.asarray(Image.open(run / row["image"]).convert("RGB"))
            xs = np.rint(np.arange(w) * ow / w).astype(int).clip(0, ow - 1)
            ys = np.rint(np.arange(h) * oh / h).astype(int).clip(0, oh - 1)
            image = rgb[ys[:, None], xs[None, :]]
            if i in (0, len(rows) // 2, len(rows) - 1):
                official, colours = reader.lift(native_image, alignment=None, stride=16, max_depth=1e30)
                yy, xx = np.mgrid[0:h:16, 0:w:16]
                z = depth[yy, xx]
                keep = valid[yy, xx] & np.isfinite(z) & (z > 0) & (z <= 1e30)
                rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(k).T
                world = (rays * z[..., None] - ext[:3, 3]) @ ext[:3, :3]
                np.testing.assert_allclose(world[keep], official, atol=1e-8, rtol=1e-8)
                np.testing.assert_array_equal(image[yy, xx][keep], colours)
                # Native sampled priors were made before +0.5 was added when
                # importing features into COLMAP. Reproduce that exact sampler
                # to check recovered full grids against the priors used to solve.
                xy = np.asarray([point.xy for point in native_image.points2D], dtype=np.float32) - .5
                resized = cv2.resize(raw.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR)
                recovered = sample_at_keypoints(xy, resized, np.float32(1), np.float32(1))
                with h5py.File(run / "vidmap/mapper_inputs/depth_maps.h5", "r") as sampled:
                    before = sampled[row["name"]]["depth"][:]
                    selected = sampled[row["name"]]["valid"][:].astype(bool) & (before > 0)
                if len(before) != len(recovered):
                    raise ValueError("Native sampled/full depth feature indices differ")
                error99 = float(np.percentile(np.abs(recovered[selected] / before[selected] - 1), 99))
                if error99 > .005:
                    raise ValueError(f"Recovered native depth differs from the optimized sampled priors: {error99}")
                checks.append({"name": row["original"], "points": len(official),
                               "maximum_position_error": float(np.max(np.abs(world[keep] - official))),
                               "recovered_prior_p99_relative_error": error99})
            np.savez_compressed(target / f"{i:06d}.npz", depth=depth.astype(np.float32),
                                confidence=confidence, image=image, intrinsics=k.astype(np.float32),
                                world_to_camera=ext.astype(np.float32), native_index=row["index"])
            audits.append({"name": row["original"], "scale": scale, "scale_source": "final native optimization"})
            if i % 100 == 0:
                print(f"Exported native depth {i + 1}/{len(rows)}", flush=True)
    write_json(run / "native_depth_scales.json", audits)
    report = json.loads((run / "run.json").read_text())
    report["dense_depth"] = {"source": "VidMap native priors and saved final optimized depth-lift scales",
        "frames": len(rows), "device": device, "external_camera_conditioning": False,
        "optimized_scale_count": len(optimized_scales), "native_lift_checks": checks,
        "pixel_convention": "Exact native DepthLiftReader grid-to-COLMAP mapping; no added half-pixel shift",
        "confidence": "Already-computed native confidence retained by output-only patch",
        "source_sha256": sha256(Path(__file__))}
    write_json(run / "run.json", report)
    print(json.dumps(report["dense_depth"], indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    args = cli.parse_args()
    export(args.run.resolve(), args.device)
