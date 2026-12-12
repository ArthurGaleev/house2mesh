#!/usr/bin/env python3
"""Exercise the real baseline on a disposable synthetic room, without house photos."""
from pathlib import Path
import json
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]


def make_capture(folder):
    folder.mkdir()
    rng = np.random.default_rng(321)
    textures = []
    for _ in range(5):
        tex = rng.integers(40, 220, (1024, 1024, 3), dtype=np.uint8)
        tex = cv2.GaussianBlur(tex, (5, 5), 0)
        for _ in range(180):
            center = tuple(int(n) for n in rng.integers(10, 1014, 2))
            color = tuple(int(n) for n in rng.integers(15, 240, 3))
            cv2.circle(tex, center, int(rng.integers(4, 16)), color, -1)
        textures.append(tex)
    width, height = 640, 480
    focal = .93 * width
    yy, xx = np.mgrid[:height, :width]
    local = np.stack([(xx + .5 - width / 2) / focal,
                      (yy + .5 - height / 2) / focal, np.ones_like(xx)], axis=-1)
    # Plane coordinate, offset, UV axes and bounds.
    planes = [(2, 5., 0, (-3., 3.), 1, (-1.5, 1.5)),
              (0, -3., 2, (0., 5.), 1, (-1.5, 1.5)),
              (0, 3., 2, (0., 5.), 1, (-1.5, 1.5)),
              (1, 1.5, 0, (-3., 3.), 2, (0., 5.)),
              (1, -1.5, 0, (-3., 3.), 2, (0., 5.))]
    for index, x in enumerate(np.linspace(-.7, .7, 7)):
        center = np.array([x, .08 * np.sin(index), .1])
        forward = np.array([-x * .5, 0., 4.9]); forward /= np.linalg.norm(forward)
        right = np.cross([0., 1., 0.], forward)
        rotation = np.column_stack([right, [0., 1., 0.], forward])
        rays = local @ rotation.T
        depth = np.full((height, width), np.inf)
        rgb = np.full((height, width, 3), 127, dtype=np.uint8)
        for texture, (axis, offset, u, ub, v, vb) in zip(textures, planes):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (offset - center[axis]) / rays[..., axis]
                xyz = center + t[..., None] * rays
            valid = ((t > 0) & (t < depth) & (xyz[..., u] >= ub[0]) & (xyz[..., u] <= ub[1])
                     & (xyz[..., v] >= vb[0]) & (xyz[..., v] <= vb[1]))
            tx = np.nan_to_num((xyz[..., u] - ub[0]) / (ub[1] - ub[0]) * 1023, nan=0, posinf=0, neginf=0)
            ty = np.nan_to_num((xyz[..., v] - vb[0]) / (vb[1] - vb[0]) * 1023, nan=0, posinf=0, neginf=0)
            sampled = cv2.remap(texture, tx.astype(np.float32), ty.astype(np.float32), cv2.INTER_LINEAR)
            rgb[valid] = sampled[valid]; depth[valid] = t[valid]
        Image.fromarray(rgb).save(folder / f"frame-{index:04d}.png")


def main():
    with tempfile.TemporaryDirectory(prefix="house2mesh-smoke-") as temporary:
        root = Path(temporary)
        make_capture(root / "photos")
        command = [str(ROOT / "scripts/stage.sh"), "classical", "--photos", str(root / "photos"),
                   "--out", str(root / "result"), "--image-side", "640", "--depth-size", "320",
                   "--threads", "2"]
        log_path = root / "smoke.log"
        with log_path.open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        if result.returncode:
            print(log_path.read_text()[-10000:])
            for log in sorted((root / "result").rglob("*.log")):
                print(log.name, log.read_text(errors="replace")[-2500:])
            raise RuntimeError(f"Native baseline failed with exit code {result.returncode}")
        report = json.loads((root / "result/run.json").read_text())
        mesh = trimesh.load(root / "result/primary.glb", force="mesh", process=False)
        assert report["unique_inputs"] == 7
        assert report["registered_inputs"] == 7, report["registered_inputs"]
        assert report["status"] == "completed", report["status"]
        assert len(mesh.faces) > 0 and np.isfinite(mesh.vertices).all()
        assert not (root / "result/.work").exists(), "Successful work should be removed by default"
        print(json.dumps({"status": "passed", "registered": report["registered_inputs"],
                          "components": len(report["components"]), "triangles": len(mesh.faces),
                          "elapsed_seconds": report["elapsed_seconds"], "device": report["device"]}))


if __name__ == "__main__":
    main()
