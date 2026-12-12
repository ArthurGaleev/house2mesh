"""DA3's pose-conditioned API with an executable camera/scale contract check."""
import argparse
import gc
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

from house2mesh.inputs import sha256, write_json
from depth_anything_3.api import DepthAnything3
from depth_anything_3.utils.pose_align import align_poses_umeyama

from house2mesh.assets import model_path

ROOT = Path(__file__).resolve().parents[2]


def load_model(device):
    config = json.loads((model_path("da3-streaming/config.json")).read_text())
    model = DepthAnything3(**config).eval()
    state = load_file(model_path("da3-streaming/model.safetensors"))
    params = list(model.named_parameters(remove_duplicate=False))
    shared = {id(p): state[n] for n, p in params if n in state}
    for n, p in params:
        if n not in state and id(p) in shared:
            state[n] = shared[id(p)]
    model.load_state_dict(state, strict=True)
    del state, shared, params
    return model.to(device)


def prepare_view(run, row):
    image = np.asarray(Image.open(run / row["image"]).convert("RGB"))
    h, w = image.shape[:2]
    if (w, h) != (row["width"], row["height"]):
        raise ValueError("Image and optimized intrinsics dimensions differ")
    scale = 504 / max(w, h)
    nw, nh = (max(14, round(v * scale / 14) * 14) for v in (w, h))
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    k = np.diag([nw / w, nh / h, 1.]) @ np.asarray(row["intrinsics_colmap"])
    # After resizing, convert COLMAP half-integer centres to DA3/Open3D's
    # integer-indexed depth raster. DA3 receives a patch-aligned image unchanged.
    k[:2, 2] -= .5
    return image, k.astype(np.float32)


def predict(model, images, extrinsics, intrinsics, audit):
    encoded = []
    handle = model.model.da3.cam_enc.register_forward_pre_hook(
        lambda module, args: encoded.append((args[0].detach().cpu().numpy(), args[1].detach().cpu().numpy())))
    original_align = model._align_to_input_extrinsics_intrinsics

    def align(ext, intr, prediction, *args, **kwargs):
        _, _, scale = align_poses_umeyama(prediction.extrinsics, ext.numpy(), ransac=len(ext) >= 10, random_state=42)
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError("Invalid DA3-to-input camera scale")
        audit["depth_multiplier_to_vidmap"] = float(1 / scale)
        return original_align(ext, intr, prediction, *args, **kwargs)

    model._align_to_input_extrinsics_intrinsics = align
    try:
        torch.manual_seed(42)
        prediction = model.inference(images, extrinsics=extrinsics.copy(), intrinsics=intrinsics.copy(),
                                     align_to_input_ext_scale=True, ref_view_strategy="middle",
                                     process_res=504, process_res_method="upper_bound_resize")
    finally:
        handle.remove()
        model._align_to_input_extrinsics_intrinsics = original_align
    if len(encoded) != 1:
        raise RuntimeError("The external cameras did not reach DA3's camera encoder exactly once")
    # Independently reproduce normalization, including torch.median's lower
    # middle value for even-sized windows.
    expected = extrinsics @ np.linalg.inv(extrinsics[0])
    distances = np.linalg.norm(np.linalg.inv(expected)[:, :3, 3], axis=1)
    norm = max(.1, float(np.sort(distances)[(len(distances) - 1) // 2]))
    expected[:, :3, 3] /= norm
    np.testing.assert_allclose(encoded[0][0][0], expected, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(encoded[0][1][0], intrinsics, atol=1e-4)
    np.testing.assert_allclose(prediction.extrinsics, extrinsics[:, :3], atol=1e-5)
    np.testing.assert_allclose(prediction.intrinsics, intrinsics, atol=1e-4)
    for field in ("depth", "conf", "extrinsics", "intrinsics"):
        if not np.isfinite(getattr(prediction, field)).all():
            raise RuntimeError("Nonfinite conditioned DA3 " + field)
    audit.update(camera_encoder_called=True, camera_normalization_checked=True,
                 output_poses_equal_native=True, output_intrinsics_equal_supplied=True)
    return prediction


def windows(count, size):
    size = min(count, size)
    starts = list(range(0, max(1, count - size + 1), max(1, size // 2)))
    if starts[-1] != count - size:
        starts.append(count - size)
    return [(start, start + size) for start in starts]


def predict_in_camera_units(model, images, extrinsics, intrinsics, audit):
    """Avoid DA3's 0.1-unit baseline clamp; undo one explicit similarity on its depth."""
    ext = np.asarray(extrinsics, dtype=np.float64)
    local = ext @ np.linalg.inv(ext[0])
    distances = np.linalg.norm(np.linalg.inv(local)[:, :3, 3], axis=1)
    unit = float(np.sort(distances)[(len(distances) - 1) // 2])
    if not np.isfinite(unit) or unit <= 1e-8:
        raise RuntimeError("Camera window has no usable translation baseline for depth-scale conditioning")
    local[:, :3, 3] /= unit
    prediction = predict(model, images, local.astype(np.float32), intrinsics, audit)
    # A point's axial z changes by this same positive factor. Keep all outputs
    # in the supplied reconstruction frame; no per-view scale fit is introduced.
    prediction.depth *= unit
    prediction.extrinsics = ext[:, :3].copy()
    audit["depth_multiplier_to_vidmap"] *= unit  # Legacy audit field: supplied camera units.
    audit.update(conditioning_frame="first camera, unit median translation baseline",
                 conditioning_unit_in_native_units=unit, returned_to_supplied_camera_frame=True)
    return prediction


def run_depth(args):
    run = args.run.resolve()
    rows = json.loads((run / "optimized_cameras.json").read_text())["cameras"]
    spans = windows(len(rows), args.window)
    owner = [min(range(len(spans)), key=lambda j: abs(i - (sum(spans[j]) - 1) / 2)
                 if spans[j][0] <= i < spans[j][1] else float("inf")) for i in range(len(rows))]
    target = run / "depth"
    target.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    model = load_model(args.device)
    audits, probe = [], None
    for j, (start, end) in enumerate(spans):
        selected = list(range(start, end))
        owned = [i for i in selected if owner[i] == j]
        prepared = [prepare_view(run, rows[i]) for i in selected]
        images, intrinsics = [p[0] for p in prepared], np.stack([p[1] for p in prepared])
        ext = np.asarray([rows[i]["world_to_camera"] for i in selected],
                         dtype=np.float64 if args.unit_invariant_cameras else np.float32)
        audit = {"window": [start, end], "retained_frames": owned}
        before = time.monotonic()
        infer = predict_in_camera_units if args.unit_invariant_cameras else predict
        prediction = infer(model, images, ext, intrinsics, audit)
        if j == 0:
            doubled = ext.copy()
            doubled[:, :3, 3] *= 2
            second_audit = {}
            second = infer(model, images, doubled, intrinsics, second_audit)
            valid = (prediction.depth > 0) & (second.depth > 0)
            relative_error = np.abs(second.depth[valid] / (2 * prediction.depth[valid]) - 1)
            error99 = float(np.percentile(relative_error, 99))
            if error99 > .02:
                raise RuntimeError(f"DA3 input-scale equivariance check failed: p99 error {error99}")
            probe = {"test": "Double all native camera translations; depth must double", "p99_relative_error": error99,
                     "normal": audit.copy(), "doubled": second_audit,
                     "pixel_convention": "COLMAP K scaled to final raster, principal point minus 0.5; DA3 performs no resize",
                     "api": "DepthAnything3.inference(extrinsics, intrinsics, align_to_input_ext_scale=True)",
                     "streaming_api_used": False}
            write_json(run / "conditioning_check.json", probe)
            del second
        for i in owned:
            local = i - start
            np.savez_compressed(target / f"{i:06d}.npz", depth=prediction.depth[local],
                                confidence=prediction.conf[local], image=prediction.processed_images[local],
                                intrinsics=prediction.intrinsics[local], world_to_camera=ext[local],
                                native_index=rows[i]["index"])
        audit["seconds"] = round(time.monotonic() - before, 3)
        audits.append(audit)
        write_json(run / "depth_windows.json", audits)
        print(f"Depth window {j + 1}/{len(spans)}: cameras {start}:{end}, scale {audit['depth_multiplier_to_vidmap']:.4g}", flush=True)
        del prediction, images, prepared
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
    report = json.loads((run / "run.json").read_text())
    report["dense_depth"] = {"frames": len(rows), "windows": len(spans), "device": args.device,
                             "model": "DA3NESTED-GIANT-LARGE-1.1", "conditioning_check": probe,
                             "source_sha256": sha256(Path(__file__))}
    write_json(run / "run.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    cli.add_argument("--window", type=int, default=12)
    cli.add_argument("--unit-invariant-cameras", action="store_true",
                     help="Condition in a unit-baseline camera frame and return depth in supplied units")
    run_depth(cli.parse_args())
