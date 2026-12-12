"""Compare a checkpoint with the official FP32 file or a BF16 reference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor/romaomega/third_party/vggtomega"))
from vggt_omega.models import VGGTOmega
from house2mesh.inputs import sha256, write_json


def check(checkpoint, mlx, out):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = VGGTOmega(enable_camera=False, enable_depth=False, enable_alignment=False)
    expected = model.state_dict()
    backbone = {k: v for k, v in state.items() if k.startswith("aggregator.")}
    model.load_state_dict(backbone, strict=True, assign=True)
    checked, mismatches = 0, []
    with safe_open(str(mlx), framework="pt", device="cpu") as reference:
        keys = {k for k in reference.keys() if k.startswith("aggregator.")}
        for key in sorted(keys):
            value = backbone[key]
            if key.endswith(".qkv.bias"):
                value = value * backbone[key.removesuffix(".bias") + ".bias_mask"]
            if key == "aggregator.patch_embed.patch_embed.proj.weight":
                value = value.permute(0, 2, 3, 1)
            other = reference.get_tensor(key)
            if value.shape != other.shape or not torch.equal(value.to(other.dtype), other):
                mismatches.append(key)
            if not torch.isfinite(value).all():
                raise ValueError("Non-finite tensor: " + key)
            checked += 1
    report = {"checkpoint_sha256": sha256(checkpoint), "reference_sha256": sha256(mlx),
              "checkpoint_tensors": len(state), "backbone_tensors": len(expected),
              "dtypes": dict(Counter(str(v.dtype) for v in state.values())),
              "strict_backbone_load": True, "compared_tensors": checked, "mismatches": mismatches,
              "scope": "All available BF16 backbone tensors equal rounded FP32 mirror after documented layout/bias folding; original FP32 file byte identity is not established"}
    write_json(out, report)
    print(json.dumps(report, indent=2), flush=True)
    if mismatches:
        raise ValueError("Mirror backbone differs from the independent BF16 conversion")


def check_official(checkpoint, official, out):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    reference = torch.load(official, map_location="cpu", weights_only=True, mmap=True)
    keys_equal = set(state) == set(reference)
    mismatches = []
    for key in sorted(set(state) & set(reference)):
        a, b = state[key], reference[key]
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            mismatches.append(key)
    report = {"checkpoint_sha256": sha256(checkpoint), "official_sha256": sha256(official),
              "checkpoint_tensors": len(state), "official_tensors": len(reference),
              "keys_equal": keys_equal, "mismatches": mismatches,
              "equal_tensors": len(set(state) & set(reference)) - len(mismatches),
              "prefixes": dict(Counter(k.split('.')[0] for k in reference)),
              "scope": "Bitwise comparison of all state tensors, including the full backbone and unused camera/depth heads; file serialization hashes recorded separately"}
    write_json(out, report)
    print(json.dumps(report, indent=2), flush=True)
    if not keys_equal or mismatches:
        raise ValueError("Checkpoint weights differ from the official file")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    reference = cli.add_mutually_exclusive_group(required=True)
    reference.add_argument("--mlx-checkpoint", type=Path)
    reference.add_argument("--official-checkpoint", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.official_checkpoint is not None:
        check_official(args.checkpoint, args.official_checkpoint, args.out)
    else:
        check(args.checkpoint, args.mlx_checkpoint, args.out)
