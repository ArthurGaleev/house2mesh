"""Select native LoMa weights while retaining Keystone's extraction/matching adapter."""
from contextlib import contextmanager
from dataclasses import replace
import json
import logging
from pathlib import Path
from unittest.mock import patch

from keystone.models import loma as adapter
from loma import LoMa as LoMaModel
from loma.loma import LoMaR

from .assets import asset_path
from .inputs import sha256
from .keystone_runtime import device_name

NativeAdapter = adapter.LoMa
ROOT = Path(__file__).resolve().parents[1]


def make_loma(variant):
    if variant == "LoMaB":
        return NativeAdapter()
    if variant != "LoMaR":
        raise ValueError(f"Unknown LoMa variant: {variant}")
    pin = json.loads((ROOT / "runtime/keystone/loma-r.json").read_text())
    checkpoint = asset_path(".cache/torch/hub/checkpoints") / pin["filename"]
    if not checkpoint.is_file() or sha256(checkpoint) != pin["sha256"]:
        raise ValueError("Run scripts/download_keystone_loma_r.py before selecting LoMa-R")
    cfg = LoMaR()
    if cfg.weights_url != pin["url"]:
        raise ValueError("Native LoMa-R URL differs from the pinned release")
    if device_name() in ("mps", "cpu"):
        cfg = replace(cfg, mp=False)
    model = NativeAdapter.__new__(NativeAdapter)
    model.num_keypoints = 4096
    model.model = LoMaModel(cfg).eval()
    logging.getLogger(__name__).info("Native %s: %d layers, %d keypoints, threshold %s, mixed precision %s, device %s, checkpoint %s",
                                   cfg.name, cfg.n_layers, model.num_keypoints, cfg.filter_threshold,
                                   cfg.mp, device_name(), pin["sha256"])
    return model


@contextmanager
def selected_loma(variant):
    # Keep the established cache wrapper and B implementation byte-for-byte intact.
    if variant == "LoMaB":
        yield
    elif variant == "LoMaR":
        with patch.object(adapter, "LoMa", lambda: make_loma(variant)):
            yield
    else:
        raise ValueError(f"Unknown LoMa variant: {variant}")
