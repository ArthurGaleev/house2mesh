"""Reproducible portability patches; native pairing/matching/solver settings stay intact."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def replace(path, before, after):
    text = path.read_text()
    if after in text:
        return
    if text.count(before) != 1:
        raise ValueError(f"Unexpected pinned source in {path}")
    path.write_text(text.replace(before, after))


def main():
    sources = json.loads((ROOT / "runtime/keystone/sources.json").read_text())
    for name, source in sources.items():
        if not isinstance(source, dict) or "url" not in source:
            continue
        actual = subprocess.check_output(["git", "-C", str(ROOT / "vendor" / name), "rev-parse", "HEAD"], text=True).strip()
        if actual != source["revision"]:
            raise ValueError(f"Unexpected {name} revision: {actual}")
    replace(ROOT / "vendor/keystone/keystone/refinement.py",
            'ThreadPoolExecutor(len(os.sched_getaffinity(0)))',
            'ThreadPoolExecutor(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))')
    replace(ROOT / "vendor/keystone/keystone/refinement.py",
            'dict(num_pairs=scene["num_pairs"], num_verified_pairs=len(scene["verified"]))',
            'dict(num_pairs=scene["num_pairs"], num_verified_pairs=len(scene["verified"]), '
            'component_image_ids=[sorted(ids) for ids in connected_components(graph)])')
    replace(ROOT / "vendor/keystone/keystone/refinement.py",
            'for round_index in range(NUM_ROUNDS):',
            'for round_index in range(NUM_ROUNDS):\n'
            '        LOGGER.info("Starting native refinement round %d/%d", round_index + 1, NUM_ROUNDS)')
    path = ROOT / "vendor/keystone/keystone/models/megaloc.py"
    replace(path, 'import numpy as np',
            'from house2mesh.keystone_runtime import device_name, load_megaloc\n\nimport numpy as np')
    replace(path, 'torch.hub.load("gmberton/MegaLoc", "get_trained_model").cuda().eval()', 'load_megaloc()')
    replace(path, 'self.transform(image.convert("RGB"))[None].cuda()',
            'self.transform(image.convert("RGB"))[None].to(device_name())')
    path = ROOT / "vendor/keystone/keystone/models/loma.py"
    replace(path, 'from loma import LoMa as LoMaModel',
            'from dataclasses import replace\nfrom house2mesh.keystone_runtime import device_name\nfrom loma import LoMa as LoMaModel')
    replace(path, 'LoMaModel(LoMaB()).eval()',
            'LoMaModel(replace(LoMaB(), mp=False) if device_name() == "mps" else LoMaB()).eval()')
    replace(path, 'indices = filter_matches(scores, self.model.cfg.filter_threshold)[0][0].cpu()',
            'if not torch.isfinite(scores).all():\n'
            '            raise RuntimeError("Nonfinite native LoMa scores; refusing silent zero matches")\n'
            '        indices = filter_matches(scores, self.model.cfg.filter_threshold)[0][0].cpu()')
    replace(ROOT / "vendor/loma/src/loma/device.py", 'if torch.cuda.is_available():',
            'import os\n\n_requested = os.environ.get("HOUSE2MESH_DEVICE")\n'
            'if _requested:\n'
            '    from house2mesh.keystone_runtime import device_name\n'
            '    device = torch.device(device_name())\n'
            '    amp_dtype = (torch.bfloat16 if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8\n'
            '                 else torch.float16 if device.type in ("cuda", "mps") else torch.bfloat16)\n'
            'elif torch.cuda.is_available():')


if __name__ == "__main__":
    main()
