"""Small executable runtime checks, separate from reconstruction quality."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from house2mesh.inputs import sha256, write_json
from vidmap.frontend.depth_loading import create_da3_window_loader
from vidmap.frontend.models.depth.da3_video import Da3Video
from vidmap.frontend.options.depth import Da3VideoOptions
from vidmap.frontend.tracking.propagation import DenseHopBuffers, DenseMatchField
from vidmap.utils.device import resolve_device


def check(run, requested, window_size=1):
    device = resolve_device(requested)
    torch.set_num_threads(6)
    tensor = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
    record = [SimpleNamespace(slot=0)]
    values = []
    for destination in (torch.device("cpu"), device):
        field = DenseMatchField(tensor.to(destination), tensor[..., 0].to(destination),
                                tensor.to(destination), (4, 3), (4, 3))
        value = DenseHopBuffers.from_fields(record, [field])
        values.append([getattr(value, name)[0] for name in ("matches", "certainty", "covariance")])
    for expected, actual in zip(*values):
        if isinstance(actual, torch.Tensor):
            actual = actual.cpu().numpy()
        np.testing.assert_array_equal(actual, expected)
    if window_size > 1:
        from house2mesh.vidmap_reuse import context
        conf, _, _, _, _, plan, _, _, _ = context(run)
        names = plan.names
        selected = [names[i] for i in (0, len(names) // 3, len(names) // 2, len(names) - 1)]
        options = conf.pipeline.depth.backend
    else:
        names = (json.loads((run / "frame_map.json").read_text())[0]["image"].removeprefix("inputs/"),)
        selected = list(names)
        options = Da3VideoOptions(compile=False)
    loader = create_da3_window_loader(run / "inputs", names, selected, window_size=window_size,
                  process_res=504, num_workers=0, pin_memory=False, stream_sequences=(names,))
    windows = list(loader)
    model = Da3Video(options, device)
    shapes = []
    hooks = [branch.backbone.register_forward_pre_hook(lambda module, args: shapes.append(list(args[0].shape)))
             for branch in (model.model.model.da3, model.model.model.da3_metric)]
    started = time.monotonic()
    torch.manual_seed(0)
    results = model.forward_windows(windows, batch_size=4)
    for hook in hooks:
        hook.remove()
    for result in results:
        for array in (result["depth"], result["conf"], result["calibration"]["K"]):
            if not np.isfinite(array).all():
                raise RuntimeError("Nonfinite native depth inference")
        if not (result["depth"] > 0).any():
            raise RuntimeError("No positive native depth")
    if any(shape[:3] != [4, window_size, 3] for shape in shapes) or len(shapes) != 2:
        raise RuntimeError("Native branches did not receive independent multi-view windows")
    batch_seconds = time.monotonic() - started
    parity = None
    if window_size > 1:
        from vidmap.utils.device import get_autocast_context
        # Compare the first native window against the released Nested forward,
        # with identical preprocessing and RNG for its sampled scale estimation.
        torch.manual_seed(0)
        autocast, _ = get_autocast_context(device)
        with torch.inference_mode(), autocast:
            original = model.model.model(windows[0]["images"][None].to(device), ref_view_strategy="middle")
        original_prediction = model._prediction(original.depth[0].cpu().numpy(),
            original.depth_conf[0].cpu().numpy(), original.intrinsics[0].float().cpu().numpy(), windows[0])
        parity = {}
        for key in ("depth", "conf"):
            reference, actual = original_prediction[key], results[0][key]
            error = float(np.max(np.abs(actual - reference) / np.maximum(np.abs(reference), 1e-3)))
            parity[key + "_maximum_relative_error"] = error
            if error > .005:
                raise RuntimeError(f"Native multi-view output differs from upstream Nested forward: {parity}")
        np.testing.assert_allclose(results[0]["calibration"]["K"], original_prediction["calibration"]["K"], rtol=1e-4, atol=1e-3)
    report = {"torch": torch.__version__, "device": str(device), "tensor_execution": True,
              "native_tracking_host_transfer": "exact values match CPU reference",
              "native_da3": {"real_images": selected, "batch_size": 4, "window_size": window_size,
                             "branch_input_shapes": shapes,
                             "center_indices": [w["center_index"] for w in windows],
                             "shape": list(results[0]["depth"].shape), "finite": True,
                             "batch_seconds": round(batch_seconds, 3), "upstream_forward_check": parity},
              "implicit_mps_fallback": False, "cuda": "tested" if device.type == "cuda" else "unverified",
              "scope": "Backend execution check; no geometry-quality conclusion",
              "source_sha256": sha256(Path(__file__))}
    write_json(run / "backend_check.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    cli.add_argument("--native-depth-window", type=int, default=1)
    args = cli.parse_args()
    check(args.run.resolve(), args.device, args.native_depth_window)
