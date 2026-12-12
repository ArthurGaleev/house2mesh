"""Real-pair full-Omega/backend/interface preflight; no reconstruction score."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import tempfile
from types import SimpleNamespace

import numpy as np
import h5py
from scipy.ndimage import map_coordinates
import torch

from house2mesh.inputs import write_json
from house2mesh.vidmap_omega import RoMaOmegaModel
from vidmap.frontend.image_dataset import ImageDatasetOptions
from vidmap.frontend.options.matching import RoMaOmegaOptions, RoMaImageOptions
from vidmap.frontend.video_images import RomaVideoImageDataset
from vidmap.utils.device import resolve_device


def check(inputs, out, requested):
    device = resolve_device(requested)
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    torch.set_num_threads(6)
    started = time.perf_counter()
    names = ["cam0/000000.png", "cam0/000001.png", "cam0/000012.png"]
    options = RoMaOmegaOptions()
    model = RoMaOmegaModel(options, device)
    assert {p.device.type for p in model.parameters()} == {device.type}
    assert model.net.matcher.vggt is model.backbone
    assert model.net.bidirectional and (model.net.H_lr, model.net.H_hr) == (800, 1280)
    counts, backbone_shapes = Counter(), []
    handles = [model.net.matcher.register_forward_hook(lambda *args: counts.update(["matcher"]))]
    handles.append(model.backbone.aggregator.register_forward_pre_hook(
        lambda module, args: backbone_shapes.append(list(args[0].shape))))
    for name, refiner in model.net.refiners.items():
        handles.append(refiner.register_forward_hook(lambda *args, name=name: counts.update(["refiner_" + name])))
    raw_snapshot = {}
    upstream_match = model.net.match

    def capture(*args, **kwargs):
        result = upstream_match(*args, **kwargs)
        if not raw_snapshot:
            for key in ("warp_AB", "precision_AB"):
                raw_snapshot[key] = result[key].float().cpu()
        return result

    model.net.match = capture
    high = RomaVideoImageDataset(inputs, ImageDatasetOptions(resize_max=1200, resize_force=True,
                                interpolation="cv2_area"), names)
    high.normalize = False
    images = [high[i]["image"][None] for i in range(3)]
    stages = {}

    def measure(label, call):
        start = time.perf_counter()
        result = call()
        stages[label] = {"seconds": time.perf_counter() - start}
        value = result.tracking_match if hasattr(result, "tracking_match") else result
        for field in ("matches", "certainty", "covariance"):
            tensor = getattr(value, field)
            if tensor is not None:
                assert torch.isfinite(tensor).all(), (label, field)
        stages[label].update(shape=list(value.matches.shape), confident_pixels=int((value.certainty > .05).sum()))
        assert stages[label]["confident_pixels"] > 0
        print(label, stages[label], flush=True)
        return result

    tracking = measure("tracking", lambda: model.match_highres_pair(None, None, images[0], images[1],
        names=names[:2], retained_names=names, lowres_resolution=1280, return_covariance=True))
    h, w = images[0].shape[-2:]
    y, x = np.array([100, h // 2, h - 100]), np.array([100, w // 2, w - 100])
    raw = raw_snapshot["warp_AB"][0].numpy()
    sampling = [(y + .5) * 1280 / h - .5, (x + .5) * 1280 / w - .5]
    expected = np.stack([map_coordinates(raw[..., i], sampling, order=1, mode="nearest") for i in range(2)], -1)
    expected = (expected + 1) * [w / 2, h / 2]
    actual = tracking.matches[0, y, x].numpy()
    np.testing.assert_allclose(actual, expected, atol=.003, rtol=0)
    # Independent double-precision inverse and scalar image sampling, rather than
    # the adapter's closed-form inverse + tensor interpolation.
    covariance = np.linalg.inv(raw_snapshot["precision_AB"][0].double().numpy())
    expected_cov = np.stack([map_coordinates(covariance[..., i, j], sampling, order=1, mode="nearest")
                              for i in range(2) for j in range(2)], -1).reshape(-1, 2, 2)
    scale = np.array([w, h]) / 1280
    expected_cov *= scale[:, None] * scale[None, :]
    np.testing.assert_allclose(tracking.covariance[0, y, x].numpy(), expected_cov, atol=.003, rtol=.002)
    assert np.linalg.eigvalsh(tracking.covariance[0, y, x].numpy()).min() > 0
    raw_snapshot.clear()
    model.net.match = upstream_match
    low = RomaVideoImageDataset(inputs, ImageDatasetOptions(resize_to_shape=(1280, 1280),
                               interpolation="torch_bicubic"), names)
    low.normalize = False
    # Same A, different B: prevents accidentally treating joint features as per-view.
    a = low[0]["image"][None]
    keyframes = measure("keyframe_batch", lambda: model.match_lowres_batch(a.repeat(2, 1, 1, 1),
        torch.stack([low[1]["image"], low[2]["image"]]), names_a=[names[0]] * 2,
        names_b=names[1:], output_size=tuple(low[0]["original_size"]), batch_size=8))
    assert not torch.equal(keyframes.matches[0], keyframes.matches[1])
    measure("lookahead", lambda: model.match_highres_pair(None, None, images[0], images[1],
        names=names[:2], retained_names=names, lowres_resolution=1280, return_covariance=True, keyframing=True, protect=True))
    measure("retrieval", lambda: model.match_highres_pair(None, None, images[0], images[2],
        names=[names[0], names[2]], retained_names=names, lowres_resolution=1280, retrieval=True))
    # Exercise the actual native retrieval caller, including retention options,
    # prefetching, RGB loader, sparse coordinate sampling and writer interface.
    from vidmap.frontend.loop_closure.matching import _match_loop_closures_streaming
    class CaptureQueue:
        def __init__(self):
            self.items = []
        def put(self, *args, **kwargs):
            self.items.append((args, kwargs))
    queue = CaptureQueue()
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        path = Path(temporary) / "sparse.h5"
        yy, xx = np.mgrid[100:h-100:40, 100:w-100:40]
        points_a = np.stack([xx.ravel(), yy.ravel()], -1).astype(np.float32)
        points_b = tracking.matches[0, yy.ravel(), xx.ravel()].numpy() - .5
        # Native sparse features are stored in original image coordinates.
        scale = np.array(high[0]["original_size"]) / np.array([w, h])
        with h5py.File(path, "w") as stream:
            for name, points in zip(names[:2], (points_a, points_b)):
                group = stream.create_group(name)
                group.create_dataset("keypoints", data=((points + .5) * scale - .5).astype(np.float32))
                group.create_dataset("num_tracking_keypoints", data=len(points))
        _match_loop_closures_streaming(SimpleNamespace(rgb_dir=inputs), path, model, [tuple(names[:2])],
            RoMaImageOptions(), 1280, device=device, lc_writer_queue=queue, lc_match_thresh=.05)
    assert queue.items, "Native retrieval did not submit matches"
    stages["native_retrieval_caller"] = {"submitted_pairs": len(queue.items)}
    assert counts["matcher"] == 6 and len(backbone_shapes) == 6
    assert all(shape == [1, 2, 3, 800, 800] for shape in backbone_shapes)
    assert all(counts["refiner_" + k] == 24 for k in model.net.refiners)
    for handle in handles:
        handle.remove()
    report = {"device": str(device), "torch": torch.__version__, "identity": model.cache_identity(options),
              "stages": stages, "module_calls": dict(counts), "joint_backbone_shapes": backbone_shapes,
              "coordinate_max_error_px": float(np.max(np.abs(actual - expected))),
              "covariance_checked": True, "strict_checkpoint_loading": True,
              "seconds": time.perf_counter() - started, "pair_mean_seconds": model.pair_seconds / model.pair_count,
              "implicit_mps_fallback": False, "scope": "Backend and integration checks on reconstruction inputs, not independent quality evidence"}
    if device.type == "mps":
        report["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    model.cpu()
    assert {p.device.type for p in model.parameters()} == {"cpu"}
    report["backbone_device_cleanup_checked"] = True
    write_json(out, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    args = cli.parse_args()
    check(args.inputs.resolve(), args.out.resolve(), args.device)
