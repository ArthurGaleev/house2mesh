"""Revalidate saved mesh evidence without rerunning fusion."""
import json

from .inputs import sha256


CAMERA_FILES = ("cameras.json", "optimized_cameras.json", "sparse_depth_samples.json")


def verify_mesh(run, report):
    receipt = json.loads((run / "completion_check.json").read_text())
    fusion = report["fusion"]
    mesh = run / "primary.glb"
    if (receipt.get("passed") is not True or fusion["triangles"] <= 0
            or receipt.get("triangles") != fusion["triangles"]
            or receipt.get("mesh_sha256") != fusion["mesh_sha256"]
            or not mesh.is_file() or not mesh.stat().st_size
            or sha256(mesh) != fusion["mesh_sha256"]):
        raise ValueError(f"Missing or changed mesh or failed completion check in {run}")
    for name in CAMERA_FILES:
        if sha256(run / name) != receipt.get("files_sha256", {}).get(name):
            raise ValueError(f"Camera file differs from completion check: {run / name}")
