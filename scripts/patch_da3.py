"""Small, explicit platform adaptations to the pinned upstream DA3 runner."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor/Depth-Anything-3"
REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"


def replace(path, before, after):
    target = UPSTREAM / path
    text = target.read_text()
    if after in text:
        return
    if before not in text:
        raise RuntimeError(f"Unexpected upstream source: {path}")
    target.write_text(text.replace(before, after))


def main():
    actual = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        raise RuntimeError(f"Expected DA3 {REVISION}, found {actual}")
    runner = "da3_streaming/da3_streaming.py"
    replace(runner, 'self.device = "cuda" if torch.cuda.is_available() else "cpu"',
            'self.device = self.config["Model"].get("device", "cuda" if torch.cuda.is_available() else "cpu")')
    replace(runner, 'torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16',
            'torch.bfloat16 if self.device == "mps" or (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16')
    replace(runner, 'with torch.cuda.amp.autocast(dtype=self.dtype):',
            'with torch.autocast(device_type=self.device, dtype=self.dtype, enabled=self.device != "cpu"):')
    replace(runner, 'self.model.load_state_dict(weight, strict=False)',
            'self.model.load_state_dict(weight, strict=True)\n        del weight')
    # Safetensors omits duplicate names for the same shared LayerNorm parameter.
    # Restore only proven aliases; strict loading still rejects missing weights.
    replace(runner, '        self.model.load_state_dict(weight, strict=True)\n        del weight',
            '        params = list(self.model.named_parameters(remove_duplicate=False))\n'
            '        shared = {id(p): weight[n] for n, p in params if n in weight}\n'
            '        for n, p in params:\n'
            '            if n not in weight and id(p) in shared:\n'
            '                weight[n] = shared[id(p)]\n'
            '        self.model.load_state_dict(weight, strict=True)\n'
            '        del weight, shared, params')
    # Emptying a device cache changes memory lifetime, not reconstruction logic.
    replace(runner, 'from datetime import datetime',
            'from datetime import datetime\n\ndef empty_device_cache():\n    if torch.cuda.is_available():\n        torch.cuda.empty_cache()\n    if torch.backends.mps.is_available():\n        torch.mps.empty_cache()\n')
    target = UPSTREAM / runner
    text = target.read_text()
    marker = 'def depth_to_point_cloud_vectorized'
    prefix, body = text.split(marker, 1)
    target.write_text(prefix + marker + body.replace('torch.cuda.empty_cache()', 'empty_device_cache()'))
    replace("da3_streaming/loop_utils/sim3utils.py",
            'from loop_utils.alignment_triton import robust_weighted_estimate_sim3_triton',
            'try:\n    from loop_utils.alignment_triton import robust_weighted_estimate_sim3_triton\nexcept ImportError:\n    robust_weighted_estimate_sim3_triton = None')
    api = "src/depth_anything_3/api.py"
    # Optional COLMAP/GS exporters must not load incompatible native runtimes
    # during depth inference. The exports retain their original implementation.
    replace(api, 'from depth_anything_3.utils.export import export',
            'def export(*args, **kwargs):\n    from depth_anything_3.utils.export import export as export_impl\n    return export_impl(*args, **kwargs)\n')
    replace(api, 'autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16',
            'autocast_dtype = torch.bfloat16 if image.device.type == "mps" or torch.cuda.is_bf16_supported() else torch.float16')
    replace(api, 'with torch.autocast(device_type=image.device.type, dtype=autocast_dtype):',
            'with torch.autocast(device_type=image.device.type, dtype=autocast_dtype, enabled=image.device.type != "cpu"):')
    replace(api, 'need_sync = device.type == "cuda"', 'need_sync = device.type in ("cuda", "mps")')
    replace(api, 'torch.cuda.synchronize(device)',
            'torch.mps.synchronize() if device.type == "mps" else torch.cuda.synchronize(device)')
    loop = "da3_streaming/loop_utils/loop_detector.py"
    replace(loop, '        embed_size = self.descriptors.shape[1]',
            '        if self.config["Model"].get("device") == "mps":\n'
            '            faiss.omp_set_num_threads(1)  # avoid mixed OpenMP worker deadlock on macOS\n'
            '        embed_size = self.descriptors.shape[1]')
    replace(loop, 'torch.load(self.ckpt_path)', 'torch.load(self.ckpt_path, map_location="cpu", weights_only=True)')
    replace(loop, 'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
            'device = torch.device(self.config["Model"].get("device", "cuda" if torch.cuda.is_available() else "cpu"))')
    replace(loop, 'device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16',
            'device_type=self.device.type, dtype=torch.float16, enabled=self.device.type != "cpu"')
    backbone = "da3_streaming/loop_utils/salad/models/backbones/dinov2.py"
    replace(backbone, 'import torch\n', 'import os\nimport torch\n')
    replace(backbone, "torch.hub.load('facebookresearch/dinov2', model_name)",
            'torch.hub.load(os.environ["HOUSE2MESH_DINOV2"], model_name, source="local", pretrained=False)')
    print("Applied explicit device/autocast adaptations; CPU alignment/solver selected in config.")


if __name__ == "__main__":
    main()
