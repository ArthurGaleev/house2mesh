"""Check the saved VidMap, Keystone or ImLoc mesh, cameras and depths."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from house2mesh.inputs import sha256, write_json
from house2mesh.mesh_check import CAMERA_FILES


def check_scale(run, report, rows, native):
    if native:
        scales = json.loads((run / "native_depth_scales.json").read_text())
        if ([s["name"] for s in scales] != [r["original"] for r in rows]
                or any(not np.isfinite(s["scale"]) or s["scale"] <= 0 for s in scales)):
            raise ValueError("Missing or invalid native VidMap depth scales")
        probes = report["dense_depth"]["native_lift_checks"]
        if ({p["name"] for p in probes} != {rows[i]["original"] for i in (0, len(rows)//2, -1)}
                or any(p["points"] <= 0 or not 0 <= p["recovered_prior_p99_relative_error"] <= .005
                       or not np.isfinite(p["maximum_position_error"]) for p in probes)):
            raise ValueError("Native VidMap depth lift checks failed")
        return {"scale_check": "native_depth_scales.json", "all_final_depth_scales_positive": True,
                "native_lift_checks": probes}
    triangulated = report.get("dense_confidence_policy") == "triangulation_valid"
    scale_file = "triangulation_check.json" if triangulated else "conditioning_check.json"
    scale = json.loads((run / scale_file).read_text())
    if triangulated and (scale["passed"] is not True or scale["checked_pixels"] <= 0):
        raise ValueError("Triangulation check failed")
    if not 0 <= scale["p99_relative_error"] <= .02:
        raise ValueError("Scale equivariance check failed")
    return {"scale_check": scale_file, "scale_equivariance_p99": scale["p99_relative_error"]}


def check(run):
    report = json.loads((run / "run.json").read_text())
    native = report["config"]["depth_source"] == "native"
    rows = json.loads((run / "optimized_cameras.json").read_text())["cameras"]
    saved = json.loads((run / "cameras.json").read_text())
    transform = np.asarray(saved["glb_from_world"])
    np.testing.assert_allclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-6)
    np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
    by_name = {c["name"]: c for c in saved["cameras"]}
    if not rows or len(by_name) != len(rows) or len(saved["cameras"]) != len(rows):
        raise ValueError("Mesh and optimized camera counts differ")
    for i, row in enumerate(rows):
        ext = np.asarray(row["world_to_camera"])
        np.testing.assert_allclose(ext[:3, :3].T @ ext[:3, :3], np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(ext[:3, :3]), 1., atol=1e-6)
        np.testing.assert_allclose(by_name[row["original"]]["world_from_camera"], transform @ np.linalg.inv(ext), atol=1e-6)
        with np.load(run / "depth" / f"{i:06d}.npz") as data:
            np.testing.assert_allclose(data["world_to_camera"], ext, atol=1e-5)
            depth = data["depth"]
            if not np.isfinite(depth).all():
                raise ValueError("Nonfinite depth")
            h, w = depth.shape
            k = np.diag([w / row["width"], h / row["height"], 1.]) @ row["intrinsics_colmap"]
            if not native:  # VidMap's native DepthLiftReader scales the COLMAP grid directly.
                k[:2, 2] -= .5
            np.testing.assert_allclose(data["intrinsics"], k, atol=1e-4)
    scale = check_scale(run, report, rows, native)
    mesh = trimesh.load(run / "primary.glb", force="mesh", process=False)
    digest = sha256(run / "primary.glb")
    if (not len(mesh.faces) or not np.isfinite(mesh.vertices).all()
            or len(mesh.visual.vertex_colors) != len(mesh.vertices)
            or np.ptp(mesh.visual.vertex_colors[:, :3]) == 0
            or digest != report["fusion"]["mesh_sha256"]
            or report["fusion"]["triangles"] != len(mesh.faces)
            or report["fusion"]["processed_frames"] != len(rows)):
        raise ValueError("Mesh geometry, colours or fusion record failed verification")
    result = {"passed": True, "cameras": len(rows), "triangles": len(mesh.faces),
              "mesh_cameras_share_rigid_transform": True, "depth_poses_intrinsics_checked": True,
              **scale, "mesh_coloured_finite": True,
              "files_sha256": {name: sha256(run / name) for name in CAMERA_FILES},
              "mesh_sha256": digest, "layout_quality": "requires visual comparison"}
    write_json(run / "completion_check.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    check(cli.parse_args().run.resolve())
