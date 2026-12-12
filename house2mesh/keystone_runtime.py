"""Explicit devices and pinned model loading for the native Keystone adapters."""
import json
import os
from pathlib import Path

from .inputs import sha256

ROOT = Path(__file__).resolve().parents[1]


def device_name():
    import torch
    device = os.environ.get("HOUSE2MESH_DEVICE", "mps")
    if device not in ("mps", "cuda", "cpu"):
        raise ValueError("Choose mps, cuda or cpu explicitly")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; no implicit CPU fallback")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return device


def load_megaloc():
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from megaloc_model import MegaLoc
    source = json.loads((ROOT / "runtime/keystone/sources.json").read_text())["megaloc_weights"]
    path = Path(hf_hub_download(source["repo"], source["filename"], revision=source["revision"]))
    if sha256(path) != source["sha256"]:
        raise ValueError("MegaLoc weight checksum mismatch")
    with torch.device("meta"):
        model = MegaLoc()
    model.load_state_dict(load_file(path), strict=True, assign=True)
    return model.to(device_name()).eval()
