"""Fuse the streaming runner's consistently scaled depths and cameras on CPU."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import open3d as o3d
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from house2mesh.inputs import sha256, write_json


def fuse(run, voxel=0.05):
    started = time.monotonic()
    report = json.loads((run / "run.json").read_text())
    poses = np.loadtxt(run / "camera_poses.txt").reshape(-1, 4, 4)
    rows = json.loads((run / "frame_map.json").read_text())
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=3 * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    # Identical camera-coordinate transform for every surface and camera.
    glb_from_world = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(poses[0])
    kept = 0
    frame_counts = []
    for i, c2w in enumerate(poses):
        with np.load(run / "results_output" / f"frame_{i}.npz") as data:
            depth = data["depth"].astype(np.float32)
            confidence = data["conf"]
            image = np.ascontiguousarray(data["image"], dtype=np.uint8)
            k = data["intrinsics"]
            if "extrinsics" in data:
                local_w2c = np.eye(4)
                local_w2c[:3] = data["extrinsics"]
                local_c2w = np.linalg.inv(local_w2c)
                scale = float(data["s"])
                expected = np.eye(4)
                expected[:3, :3] = data["R"] @ local_c2w[:3, :3]
                expected[:3, 3] = scale * (data["R"] @ local_c2w[:3, 3]) + data["T"]
                if not np.allclose(expected, c2w, atol=1e-5, rtol=1e-5):
                    raise RuntimeError(f"Camera/depth alignment mismatch at frame {i}")
        threshold = float(np.mean(confidence) * .75)
        valid = np.isfinite(depth) & (depth > 0) & (depth <= 15) & (confidence > threshold)
        depth[~valid] = 0
        count = int(valid.sum()); kept += count; frame_counts.append(count)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(image), o3d.geometry.Image(np.ascontiguousarray(depth)),
            depth_scale=1., depth_trunc=15., convert_rgb_to_intensity=False)
        h, w = depth.shape
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        volume.integrate(rgbd, intrinsic, np.linalg.inv(c2w))
        if i % 50 == 0:
            print(f"Fused {i + 1}/{len(poses)} frames", flush=True)
    surface = volume.extract_triangle_mesh()
    surface.remove_degenerate_triangles(); surface.remove_duplicated_triangles()
    surface.remove_unreferenced_vertices(); surface.compute_vertex_normals()
    if len(surface.triangles) == 0:
        raise RuntimeError("TSDF yielded no triangles")
    surface.transform(glb_from_world)
    o3d.io.write_triangle_mesh(str(run / "mesh.ply"), surface)
    srgb = np.asarray(surface.vertex_colors)
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    mesh = trimesh.Trimesh(vertices=np.asarray(surface.vertices), faces=np.asarray(surface.triangles),
                           vertex_colors=np.column_stack([np.rint(linear * 255).astype(np.uint8),
                                                         np.full(len(linear), 255, np.uint8)]), process=False)
    mesh.export(run / "primary.glb")
    cameras = [{"name": row["original"], "world_from_camera": (glb_from_world @ pose).tolist()}
               for row, pose in zip(rows, poses)]
    write_json(run / "cameras.json", {"glb_from_world": glb_from_world.tolist(),
                                      "camera_axes": "OpenCV: x right, y down, z forward",
                                      "cameras": cameras})
    fusion = {"method": "Open3D scalable TSDF", "device": "cpu", "voxel_size": voxel,
              "sdf_truncation": voxel * 3, "depth_limit": 15,
              "confidence_filter": "confidence > 0.75 * per-frame mean",
              "scale": "DA3 metric prior, globally adjusted; not a measured metre guarantee",
              "processed_frames": len(poses), "accepted_depth_pixels": kept,
              "frames_with_depth": sum(n > 0 for n in frame_counts),
              "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
              "bounds": mesh.bounds.tolist(), "seconds": round(time.monotonic() - started, 3),
              "mesh_sha256": sha256(run / "primary.glb")}
    write_json(run / "fusion.json", fusion)
    report.update(status="completed", fusion=fusion, mesh="primary.glb", cameras="cameras.json")
    write_json(run / "run.json", report)
    print(json.dumps(fusion, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--voxel", type=float, default=.05)
    args = cli.parse_args()
    fuse(args.run.resolve(), args.voxel)
