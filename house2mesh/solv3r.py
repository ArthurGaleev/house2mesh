"""Pinned native Solv3R cameras; explicit neural backend and CPU ray fitting."""
import contextlib
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
import types
from unittest.mock import patch

import numpy as np
import torch

from .inputs import sha256, write_json
from .keystone_runtime import device_name

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


def identity():
    pins = json.loads((ROOT / "runtime/solv3r/sources.json").read_text())
    folder = ROOT / "vendor/solv3r"
    revision = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if revision != pins["solv3r"]["revision"] or subprocess.check_output(["git", "-C", str(folder), "diff", "HEAD", "--"]):
        raise ValueError("Solv3R source is not the unmodified pinned revision")
    return pins


def split_attention(q, k, v, query_chunk=512):
    """Exact full-key attention in query blocks; no view/token removal or local attention."""
    return torch.cat([torch.nn.functional.scaled_dot_product_attention(
        q[..., start:start + query_chunk, :], k, v, dropout_p=0.0)
        for start in range(0, q.shape[-2], query_chunk)], dim=-2)


def bounded_global_attention(attn, x, pos=None):
    batch, count, channels = x.shape
    qkv = attn.qkv(x).reshape(batch, count, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    if attn.rope is not None and pos is not None:
        q, k = attn.rope(q, pos), attn.rope(k, pos)
    result = split_attention(q, k, v)
    return attn.proj(result.transpose(1, 2).reshape(batch, count, channels))


class NativeSolv3R:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        pins = identity()
        weight = pins["weights"]
        path = Path(hf_hub_download(weight["repo"], weight["filename"], revision=weight["revision"],
                                    local_files_only=True, token=False))
        if sha256(path) != weight["sha256"]:
            raise ValueError("Solv3R checkpoint checksum mismatch")
        sys.path.insert(0, str(ROOT / "vendor/solv3r"))
        import solv3r.model as implementation
        from keystone.models.solv3r import Solv3R as Adapter
        self.device = device_name()
        self.implementation = implementation
        self.adapter = Adapter.__new__(Adapter)
        self.adapter.streaming = False
        self.adapter.model = implementation.Solv3R.from_pretrained(str(path), device=self.device)
        if self.device == "mps":
            attn = self.adapter.model.net.block.global_attn.attn
            attn.forward = types.MethodType(bounded_global_attention, attn)
        self.calls = 0
        self.adapter.model.net.block.register_forward_hook(self._progress)
        LOG.info("Solv3R: %s, %s; native 504px / 16 calls, CPU ray fit, no implicit fallback",
                 self.device, "BF16 autocast" if self.device == "cuda" else "FP32")

    def _progress(self, module, inputs, result):
        self.calls += 1
        if self.calls == 1 or self.calls % 4 == 0:
            if self.device == "mps":
                torch.mps.synchronize()
            LOG.info("Solv3R loop %d/16", self.calls)

    @torch.inference_mode()
    def predict(self, paths):
        from keystone.models import solv3r as adapter
        original_fit = self.implementation.cameras_from_rays
        self.calls = 0
        torch.manual_seed(42)
        autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)) if self.device == "cuda" else contextlib.nullcontext
        # The native fit uses SVD/QR and RANSAC. Run that geometry explicitly on
        # CPU; keep the native algorithm, padding mask and all model outputs.
        def fit(rays, weights):
            return original_fit(rays.float().cpu(), weights.float().cpu())
        with patch.object(self.implementation, "autocast", autocast), patch.object(adapter, "cameras_from_rays", fit):
            result = self.adapter.predict(paths)
        validate_prediction(*result)
        return result


def validate_prediction(poses, intrinsics, transforms):
    if not all(np.isfinite(x).all() for x in (poses, intrinsics, transforms)):
        raise ValueError("Nonfinite Solv3R prediction")
    if np.any(intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("Nonpositive predicted focal length")
    rotation = poses[:, :3, :3]
    np.testing.assert_allclose(rotation @ rotation.transpose(0, 2, 1), np.broadcast_to(np.eye(3), rotation.shape), atol=2e-5)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=2e-5)
    np.testing.assert_allclose(np.linalg.solve(transforms, transforms @ intrinsics), intrinsics, atol=1e-5)


def initialize(run, config, scene):
    from keystone.alignment import merge_chunks
    from keystone.chunking import make_chunks
    from keystone.io import ResultFile, write_cameras
    from keystone.cameras import read_initial_cameras, group_cameras
    import pycolmap

    chunks = make_chunks("sequence", scene.image_names, config.chunk_size)
    cache = run / "initial/chunks"
    cache.mkdir(parents=True, exist_ok=True)
    predictions, model = [], None
    metadata = json.loads((run / "run.json").read_text())
    for number, chunk in enumerate(chunks):
        path = cache / f"{number:03d}.npz"
        LOG.info("Solv3R chunk %d/%d (%d images)", number + 1, len(chunks), len(chunk))
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["indices"], chunk)
                prediction = tuple(saved[k] for k in ("poses", "intrinsics", "transforms"))
            validate_prediction(*prediction)
        else:
            if model is None:
                model = NativeSolv3R()
            started = time.monotonic()
            prediction = model.predict([scene.image_paths[i] for i in chunk])
            temporary = path.with_suffix(".partial.npz")
            np.savez_compressed(temporary, indices=chunk, poses=prediction[0], intrinsics=prediction[1], transforms=prediction[2])
            temporary.replace(path)
            LOG.info("Solv3R chunk %d saved, %.1f seconds", number + 1, time.monotonic() - started)
        predictions.append(prediction)
        if metadata["device"] == "mps":
            torch.mps.empty_cache()
    poses, owner = merge_chunks(chunks, [p[0] for p in predictions], len(scene.image_names))
    rows = [int(np.flatnonzero(chunks[k] == i)[0]) for i, k in enumerate(owner)]
    intrinsics, transforms = (np.stack([predictions[k][part][row] for k, row in zip(owner, rows)]) for part in (1, 2))
    with ResultFile(config.ff_path("solv3r"), dataset=config.dataset, model="solv3r") as result:
        with result.scene(scene) as group:
            write_cameras(group, poses, intrinsics, scene.image_sizes, transforms, source="feed-forward")
        group = result.file["scenes/scene"]
        native_poses, centered = read_initial_cameras(group, scene.image_names)
    np.testing.assert_allclose(native_poses, poses, equal_nan=True)
    np.testing.assert_allclose(centered[:, :2, 2], np.asarray(scene.image_sizes)[:, ::-1] / 2)
    groups, params = group_cameras(centered, scene.image_sizes, config.shared_camera)
    initial = pycolmap.Reconstruction()
    for i, name in enumerate(scene.image_names):
        camera_id = int(groups[i]) + 1
        if camera_id not in initial.cameras:
            height, width = map(int, scene.image_sizes[i])
            initial.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=camera_id, model="PINHOLE", width=width, height=height,
                                                               params=params[groups[i]], has_prior_focal_length=True))
        image = pycolmap.Image(name=name, image_id=i + 1, camera_id=camera_id)
        if np.isfinite(poses[i]).all():
            initial.add_image_with_trivial_frame(image, pycolmap.Rigid3d(poses[i, :3]).inverse())
            np.testing.assert_allclose(initial.images[i + 1].cam_from_world().matrix(), np.linalg.inv(poses[i])[:3], atol=2e-5)
        else:
            initial.add_image_with_trivial_frame(image)
    dest = run / "initial/sparse"
    dest.mkdir(exist_ok=True)
    initial.write_binary(dest)
    if (run / "reference/sparse").exists():
        from scripts.stages.run_keystone import dense_unit_similarity
        from copy import deepcopy
        reference = pycolmap.Reconstruction(run / "reference/sparse")
        pairs = [(im, reference.find_image_with_name(im.name)) for im in initial.images.values() if im.has_pose]
        pairs = [(a, b) for a, b in pairs if b is not None and b.has_pose]
        scale, rotation, translation, keep = dense_unit_similarity(
            np.array([a.projection_center() for a, b in pairs]), np.array([b.projection_center() for a, b in pairs]))
        normalized = deepcopy(initial)
        normalized.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(rotation), translation))
        target = run / "initial/dense-reference"
        target.mkdir(exist_ok=True)
        normalized.write_binary(target)
        write_json(run / "initial/meshing_units.json", {
            "purpose": "one global similarity for comparable voxel units/viewing; never fed to Keystone",
            "reference": metadata["reused_from"], "scale": scale, "rotation": rotation.tolist(),
            "translation": translation.tolist(), "fit_cameras": int(keep.sum()), "shared_cameras": len(pairs),
            "native_initialization_unchanged": True, "relative_geometry_unchanged": True})
    registered = np.isfinite(poses).all(axis=(1, 2))
    write_json(run / "initialization_check.json", {
        "model": "Solv3R", "eligible": len(scene.image_names), "initial_registered": int(registered.sum()),
        "missing_initial_names": [n for n, ok in zip(scene.image_names, registered) if not ok],
        "chunk_sizes": [len(c) for c in chunks], "owner_chunk": owner.tolist(),
        "calls": 16, "native_chunk_alignment": True, "principal_point_centered_by_native_reader": True,
        "pose_inverse_roundtrip": True, "calibration_fixed": False,
        "backend": metadata["device"], "ray_fit_backend": "cpu", "unlinked_poses_remain_nan": True,
        "raw_chunk_predictions_preserved": True,
        "initial_model_sha256": {p.name: sha256(p) for p in dest.glob("*.bin")}})
