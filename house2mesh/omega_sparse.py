"""Full RoMa-Ω on fixed per-image observations, with portable compact exports.

Coordinates use COLMAP corners: the first pixel centre is (0.5, 0.5).
Use the released match_keypoints rule (forward mutual nearest neighbours),
not independent pair samples that cannot form stable multi-view tracks.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .inputs import json_digest, sha256

from .assets import model_path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "omega-fixed-observations-v1"
_AMP_DEVICE = "cpu"
_AMP_PRECISION = "fp32"


def amp_context(enabled=True):
    """Explicit inference arithmetic; model weights remain FP32."""
    return torch.autocast(_AMP_DEVICE, dtype={"fp16": torch.float16, "bf16": torch.bfloat16,
                                            "fp32": torch.float32}[_AMP_PRECISION],
                          enabled=enabled and _AMP_PRECISION != "fp32")


def source_overlay(device, precision):
    """Patch only autocast/device selection in an isolated, hash-bound source copy."""
    pins = json.loads((ROOT / "runtime/vidmap/omega.json").read_text())
    source = ROOT / "vendor/romaomega"
    for folder, expected in ((source, pins["source"]["revision"]),
                             (source / "third_party/vggtomega", pins["vggt_source_revision"])):
        actual = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise ValueError("Omega source pin differs")
    changes = subprocess.check_output(["git", "-C", str(source), "diff", "--name-only"], text=True).splitlines()
    if set(changes) - {"src/romaomega/device.py"}:
        raise ValueError("Unexpected Omega source modifications")
    target = ROOT / ".work/omega-sparse-source" / (str(device).replace(":", "-") + "-" + precision)
    package = target / "romaomega"
    shutil.copytree(source / "src/romaomega", package, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    original_device = subprocess.check_output(["git", "-C", str(source), "show", "HEAD:src/romaomega/device.py"], text=True)
    (package / "device.py").write_text(original_device + "\nimport os\ndevice = torch.device(os.environ['HOUSE2MESH_OMEGA_DEVICE'])\n")
    edits = {
        "matcher.py": [("torch.autocast(device.type, torch.bfloat16, enabled=self.cfg.enable_amp)", "amp_context(self.cfg.enable_amp)")],
        "refiner.py": [("torch.autocast(\n            device_type=device.type, enabled=self.enable_amp, dtype=torch.bfloat16\n        )", "amp_context(self.enable_amp)")],
        "features.py": [("torch.autocast(device.type, torch.bfloat16, enabled=enable_amp)", "amp_context(enable_amp)"),
                        ("torch.autocast(device_type=\"cuda\", enabled=True, dtype=torch.bfloat16)", "amp_context(True)")],
    }
    if precision != "native":
        for name, replacements in edits.items():
            path = package / name
            text = path.read_text()
            for old, new in replacements:
                if text.count(old) != 1:
                    raise ValueError("Unexpected autocast source: " + name)
                text = text.replace(old, new)
            addition = "from house2mesh.omega_sparse import amp_context\n"
            future = "from __future__ import annotations\n"
            path.write_text(text.replace(future, future + addition, 1) if future in text else addition + text)
    identity = {name: sha256(package / name) for name in ("device.py", *edits)}
    sys.path[:0] = [str(target), str(source / "third_party/vggtomega")]
    return pins, identity


def load_model(device="mps", precision="native"):
    global _AMP_DEVICE, _AMP_PRECISION
    device = torch.device(device)
    if precision not in ("native", "fp32", "fp16", "bf16"):
        raise ValueError("Explicit precision required")
    if "romaomega" in sys.modules:
        raise RuntimeError("Load each Omega precision/device in a fresh worker")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 requires native GPU support")
    _AMP_DEVICE, _AMP_PRECISION = device.type, precision
    os.environ["HOUSE2MESH_OMEGA_DEVICE"] = str(device)
    pins, overlay = source_overlay(device, precision)
    assets = model_path("romaomega")
    hashes = {}
    for path, expected in ((assets / pins["backbone"]["filename"], (pins["backbone"]["sha256"], pins["backbone"]["original_file_sha256"])),
                           (assets / "romaomega.pth", (pins["matcher"]["sha256"],)),
                           (Path(torch.hub.get_dir()) / "checkpoints/vgg19_bn-c79401a0.pth", (pins["vgg19bn_initialization"]["sha256"],))):
        digest = sha256(path)
        if digest not in expected:
            raise ValueError("Weight checksum differs: " + path.name)
        hashes[path.name] = digest
    from romaomega.matcher import Matcher
    from romaomega.vggtroma import VGGTRoMa
    torch.set_num_threads(2 if device.type == "cuda" else 6)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = VGGTRoMa(VGGTRoMa.Cfg(matcher=Matcher.Cfg(vggt_checkpoint=str(assets / pins["backbone"]["filename"])),
                                compile=False, stage="inference", setting="precise"))
    state = torch.load(assets / "romaomega.pth", map_location="cpu", weights_only=True)
    if not state or any(not (k.startswith("module.") or k == "n_averaged") for k in state):
        raise ValueError("Unexpected EMA checkpoint")
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items() if k.startswith("module.")}, strict=True)
    del state
    model.apply_setting("precise")
    model.eval().requires_grad_(False).to(device)
    model.matcher.vggt.eval().requires_grad_(False).to(device)
    identity = {"schema": SCHEMA, "pins": pins, "weight_sha256": hashes, "overlay_sha256": overlay,
                "adapter_sha256": sha256(Path(__file__)), "torch": torch.__version__, "cuda": torch.version.cuda,
                "device_type": device.type, "precision": precision, "resolutions": [800, 1280], "bidirectional": True,
                "microbatch": 1, "weight_dtype": "float32", "tf32": False}
    return model, identity


def normalize(points, size_hw):
    h, w = map(int, size_hw)
    points = torch.as_tensor(points, dtype=torch.float32)
    if points.ndim != 2 or points.shape[1] != 2 or not torch.isfinite(points).all():
        raise ValueError("Invalid image observations")
    if not ((points >= 0).all() and (points < points.new_tensor([w, h])).all()):
        raise ValueError("Observations lie outside image")
    return 2 * points / points.new_tensor([w, h]) - 1


def sample_points(field, normalized_points):
    grid = normalized_points.to(field.device)[None, None]
    return F.grid_sample(field.float().permute(0, 3, 1, 2), grid, mode="bilinear",
                         align_corners=False)[0, :, 0].T


def snap_samples(predicted, target, confidence, max_dist=.005, cert_th=.05):
    """Equivalent to upstream match_keypoints, using its exact distance/tie rule."""
    distances = torch.cdist(predicted.float(), target.float())
    indices = torch.nonzero((distances == distances.min(dim=-1, keepdim=True).values)
                            & (distances == distances.min(dim=-2, keepdim=True).values)
                            & (confidence.reshape(-1, 1) > cert_th) & (distances < max_dist))
    return indices


@torch.inference_mode()
def match_pair(model, first, second, points_a, points_b, size_a, size_b, max_dist=.005, cert_th=.05):
    if (model.H_lr, model.H_hr, model.bidirectional) != (800, 1280, True):
        raise ValueError("Full precise bidirectional Omega required")
    prediction = model.match(str(first), str(second))
    a = normalize(points_a, size_a).to(prediction["warp_AB"].device)
    b = normalize(points_b, size_b).to(a.device)
    values = {}
    for direction, points in (("AB", a), ("BA", b)):
        for field in ("warp", "overlap"):
            raw = prediction[field + "_" + direction]
            if raw is None or not torch.isfinite(raw).all():
                raise ValueError("Nonfinite/incomplete Omega prediction")
            sampled = sample_points(raw, points)
            values[field.lower() + "_" + direction.lower()] = sampled.cpu().numpy().astype(np.float32)
    indices = model.match_keypoints(a, b, prediction["warp_AB"].float(), prediction["overlap_AB"].float(),
                                   return_inds=True, max_dist=max_dist, cert_th=cert_th)
    values["matches"] = torch.stack(indices, -1).cpu().numpy().astype(np.uint32)
    return values


def save_pair(path, values, identity):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, identity=np.asarray(json_digest(identity)), **values)
    pending.replace(path)


def check_pair(path, identity, count_a, count_b):
    with np.load(path, allow_pickle=False) as data:
        if str(data["identity"]) != json_digest(identity):
            raise ValueError("Pair cache identity differs")
        values = {k: data[k].copy() for k in data.files if k != "identity"}
    for direction, count in (("ab", count_a), ("ba", count_b)):
        for field, channels in (("warp", 2), ("overlap", 1)):
            value = values[field + "_" + direction]
            if value.dtype != np.float32 or value.shape != (count, channels) or not np.isfinite(value).all():
                raise ValueError("Invalid sampled Omega field")
    matches = values["matches"]
    if matches.dtype != np.uint32 or matches.ndim != 2 or matches.shape[1] != 2:
        raise ValueError("Invalid match indices")
    if len(matches) and ((matches[:, 0] >= count_a).any() or (matches[:, 1] >= count_b).any()):
        raise ValueError("Match index out of range")
    return values
