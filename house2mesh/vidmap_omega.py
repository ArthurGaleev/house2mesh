"""Full RoMa-Omega through VidMap's matcher interface, with explicit geometry.

Omega's joint two-view backbone cannot use VidMap's per-image RoMaV2 cache.
Every requested pair runs the released coarse matcher and both refiner passes.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from vidmap.frontend.cache import semantic_config
from vidmap.frontend.models.romav2 import RoMaMatch
from vidmap.frontend.models.tracker import KeyframeMatch

from .assets import model_path

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "runtime/vidmap/omega.json").read_text())
ASSETS = model_path("romaomega")
logger = logging.getLogger("vidmap.romaomega")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def verified_assets():
    backbone_path = ASSETS / PINS["backbone"]["filename"]
    backbone_sha = _sha256(backbone_path)
    if backbone_sha not in (PINS["backbone"]["sha256"], PINS["backbone"]["original_file_sha256"]):
        raise ValueError("RoMa-Omega backbone checksum mismatch: " + str(backbone_path))
    for path, expected in ((ASSETS / "romaomega.pth", PINS["matcher"]["sha256"]),
                           (Path(torch.hub.get_dir()) / "checkpoints/vgg19_bn-c79401a0.pth",
                            PINS["vgg19bn_initialization"]["sha256"])):
        if _sha256(path) != expected:
            raise ValueError("RoMa-Omega checkpoint checksum mismatch: " + str(path))
    for path, revision in ((ROOT / "vendor/romaomega", PINS["source"]["revision"]),
                           (ROOT / "vendor/romaomega/third_party/vggtomega", PINS["vggt_source_revision"])):
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError("RoMa-Omega source revision mismatch")
    official = backbone_sha == PINS["backbone"]["original_file_sha256"]
    return {"verified": True, "pins": PINS, "loaded_backbone": {
        "sha256": backbone_sha,
        "repository": PINS["backbone"]["original_repository" if official else "repository"],
        "revision": PINS["backbone"]["original_revision" if official else "revision"],
        "origin": "official" if official else "mirror"}}


def _resize_field(value, shape):
    """Sample at pixel centres, preserving the source image's full extent."""
    if tuple(value.shape[1:3]) == tuple(shape):
        return value
    batch, _, _, *channels = value.shape
    field = value.reshape(batch, value.shape[1], value.shape[2], -1).permute(0, 3, 1, 2)
    field = F.interpolate(field, size=shape, mode="bilinear", align_corners=False)
    return field.permute(0, 2, 3, 1).reshape(batch, *shape, *channels)


def pixel_match(prediction, *, target_size, source_shape=None, return_covariance=False):
    """Normalized warp -> target corner pixels; covariance -> target pixel².

    Omega trains precision against residual * (W,H)/2 at the inference image
    resolution (loss.py:compute_precision_loss). Resizing only the warp would
    therefore give incorrect uncertainty, particularly for rectangular images.
    VidMap's tracking kernels subtract 0.5 to obtain integer-centred keypoints.
    """
    warp = prediction["warp_AB"].float()
    confidence = prediction["confidence_AB"].float()
    height, width = warp.shape[1:3]
    if confidence.shape[-1] != 4:
        raise ValueError("Full refined Omega output (including precision) is required")
    if source_shape is None:
        source_shape = (height, width)
    matches = (_resize_field(warp, source_shape) + 1) * warp.new_tensor(target_size) / 2
    certainty = _resize_field(prediction["overlap_AB"].float(), source_shape)[..., 0]
    covariance = None
    if return_covariance:
        from vidmap.utils.small_matrix import fast_inverse_2x2

        covariance = fast_inverse_2x2(prediction["precision_AB"].float())
        covariance = _resize_field(covariance, source_shape)
        scale = covariance.new_tensor((target_size[0] / width, target_size[1] / height))
        covariance = covariance * scale[:, None] * scale[None, :]
    return RoMaMatch(matches.cpu(), certainty.cpu(), None if covariance is None else covariance.cpu())


def keyframe_prediction(points, matches, certainty, size, threshold):
    """Sample Omega's pixel-centred source field using VidMap corner keypoints."""
    points = torch.as_tensor(points, dtype=matches.dtype, device=matches.device)
    if not len(points):
        return points, certainty.new_empty(0), torch.empty(0, dtype=torch.bool, device=points.device)
    # VidMap keyframe points are zero-based raster positions; Omega normalized
    # coordinates use the image edges at -1/+1. Include the half-pixel offset.
    grid = (2 * (points + .5) / points.new_tensor(size) - 1)[None, :, None]
    predicted = F.grid_sample(matches.permute(2, 0, 1)[None], grid,
                              mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].T - .5
    scores = F.grid_sample(certainty[None, None], grid,
                           mode="bilinear", padding_mode="border", align_corners=False)[0, 0, :, 0]
    valid = ((predicted >= 0) & (predicted < predicted.new_tensor(size))).all(-1) & (scores > threshold)
    return predicted, scores, valid


class RoMaOmegaModel(torch.nn.Module):
    needs_lowres_images = False
    normalize_keyframe_images = False  # Omega normalizes internally, accepts RGB [0,1].

    def __init__(self, conf, device):
        super().__init__()
        if conf.name != "romaomega" or conf.compile:
            raise ValueError("RoMa-Omega requires its explicit uncompiled configuration")
        verified_assets()
        self.conf, self.device = conf, torch.device(device)
        if "romaomega.device" in sys.modules and sys.modules["romaomega.device"].device != self.device:
            raise ValueError("RoMa-Omega was already imported with a different backend")
        os.environ["HOUSE2MESH_OMEGA_DEVICE"] = str(self.device)
        sys.path.insert(0, str(ROOT / "vendor/romaomega/src"))
        sys.path.insert(0, str(ROOT / "vendor/romaomega/third_party/vggtomega"))
        from romaomega.matcher import Matcher
        from romaomega.vggtroma import VGGTRoMa

        torch.set_float32_matmul_precision("highest")
        cfg = VGGTRoMa.Cfg(matcher=Matcher.Cfg(vggt_checkpoint=str(ASSETS / PINS["backbone"]["filename"])),
                          compile=False, stage="inference", setting="precise")
        self.net = VGGTRoMa(cfg)
        weights = torch.load(ASSETS / "romaomega.pth", map_location="cpu", weights_only=True)
        if not weights or any(not (key.startswith("module.") or key == "n_averaged") for key in weights):
            raise ValueError("Unexpected released Omega EMA checkpoint structure")
        weights = {key.removeprefix("module."): value for key, value in weights.items() if key.startswith("module.")}
        self.net.load_state_dict(weights, strict=True)
        self.net.apply_setting("precise")
        # Upstream deliberately hides this frozen module from .to/.eval for EMA
        # training. Register it here so VidMap ownership/cleanup moves it too.
        self.backbone = self.net.matcher.vggt
        self.eval().requires_grad_(False).to(self.device)
        self.pair_count, self.pair_seconds = 0, 0.
        logger.info("Full RoMa-Omega: precise 800/1280, both directions, microbatch 1, FP32 %s backbone, %s",
                    verified_assets()["loaded_backbone"]["origin"], device)

    @staticmethod
    def cache_identity(conf):
        return {"matcher": "romaomega", "assets": verified_assets(),
                "adapter_sha256": _sha256(Path(__file__)), "torch": torch.__version__,
                "config": semantic_config(conf), "pair_feature_cache": False,
                "keyframe_resolution": 1280, "coordinate_contract": "pixel-centres-v1"}

    @staticmethod
    def keyframe_cache_identity(conf, track_options):
        identity = RoMaOmegaModel.cache_identity(conf)
        if track_options is not None:
            identity["lookahead_tracks"] = semantic_config(track_options)
        return identity

    @staticmethod
    def keyframe_image_options(options):
        if options.resize_to_shape not in (None, (1280, 1280)) or options.coarse_only:
            raise ValueError("This Omega variant retains the complete precise pipeline")
        return replace(options, resize_to_shape=(1280, 1280))

    def prefetch_images(self, inputs, image_keys, *, image_names=None):
        yield from inputs

    @staticmethod
    def keyframe_match(matches, certainty, size, tracking_match=None):
        return KeyframeMatch(lambda points, threshold: keyframe_prediction(points, matches, certainty, size, threshold),
                             size, size, tracking_match)

    @contextmanager
    def keyframe_matches(self, loader, original_width, original_height, *, batch_size, coarse_only=False):
        # One pair at a time on both explicit backends. No discarded matches,
        # approximate layers, or persistent pair-conditioned feature reuse.
        def iterate():
            for batch in loader:
                result = self.match_lowres_batch(batch["im_A_batch"], batch["im_B_batch"],
                    names_a=batch["names_A"], names_b=batch["names_B"],
                    output_size=(original_width, original_height), batch_size=batch_size, coarse_only=coarse_only)
                yield [self.keyframe_match(w, c, (original_width, original_height))
                       for w, c in zip(result.matches, result.certainty)]
        batches = iterate()
        try:
            yield batches
        finally:
            batches.close()

    @torch.inference_mode()
    def _match(self, image_a, image_b, *, target_size, source_shape=None, covariance=False):
        if image_a.shape[0] != 1 or image_b.shape[0] != 1:
            raise ValueError("Omega inference uses one pair per microbatch")
        start = time.perf_counter()
        # .match is the upstream public path: 800 coarse input, then all own
        # refiners at 800 and 1280, bidirectional, using its bicubic preprocessing.
        raw = self.net.match(image_a.to(self.device), image_b.to(self.device))
        result = pixel_match(raw, target_size=target_size, source_shape=source_shape, return_covariance=covariance)
        self.pair_count += 1
        elapsed = time.perf_counter() - start
        self.pair_seconds += elapsed
        if self.pair_count <= 3 or self.pair_count % 10 == 0:
            logger.info("Omega pairs=%d last=%.2fs mean=%.2fs", self.pair_count, elapsed, self.pair_seconds / self.pair_count)
        return result

    def match_lowres_batch(self, image_a, image_b, *, names_a, names_b, output_size, batch_size, coarse_only=False):
        count = len(names_a)
        if coarse_only or not 0 < count <= batch_size or count != len(names_b) or count != len(image_a) or count != len(image_b):
            raise ValueError("Invalid full Omega keyframe batch")
        results = [self._match(image_a[i:i+1], image_b[i:i+1], target_size=output_size) for i in range(count)]
        return RoMaMatch(torch.cat([r.matches for r in results]), torch.cat([r.certainty for r in results]))

    def match_highres_pair(self, image_a_lowres, image_b_lowres, image_a_highres, image_b_highres, *,
                          names, retained_names, lowres_resolution, return_covariance=False,
                          protect=False, keyframing=False, retrieval=False):
        if len(names) != 2 or not set(names) <= set(retained_names):
            raise ValueError("Invalid live pair names")
        source_shape = tuple(image_a_highres.shape[-2:])
        target_size = tuple(image_b_highres.shape[-2:][::-1])
        if image_a_highres.shape != image_b_highres.shape:
            raise ValueError("VidMap monocular tracking expects equal image dimensions")
        output = self._match(image_a_highres, image_b_highres, target_size=target_size,
                             source_shape=source_shape, covariance=return_covariance)
        if keyframing:
            return self.keyframe_match(output.matches[0], output.certainty[0], target_size, output)
        return output
