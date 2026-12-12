"""Cross-view filter frozen-camera depths, then export coloured TSDF geometry."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import cv2
import numpy as np
import open3d as o3d
import trimesh

from house2mesh.dense_geometry import consistent_pixels, camera_view_export
from house2mesh.inputs import sha256, write_json


def check_glb_capacity(vertices, triangles):
    # This exporter uses float32 XYZ, uint8 RGBA and uint32 triangle indices.
    # JSON/chunk headers add more bytes. Reject an impossible payload before
    # allocating trimesh copies or writing the optional, larger PLY artifact.
    minimum_bytes = int(vertices) * 16 + int(triangles) * 12
    if minimum_bytes >= 2**32:
        raise ValueError(
            f'TSDF has {vertices:,} vertices / {triangles:,} triangles; its '
            f'{minimum_bytes:,}-byte binary payload exceeds the GLB length field. '
            'Inspect camera/component scales before remeshing. No geometry was removed.')


def export_glb_atomic(mesh, destination):
    check_glb_capacity(len(mesh.vertices), len(mesh.faces))
    payload = mesh.export(file_type='glb')
    if (len(payload) < 12 or len(payload) >= 2**32
            or struct.unpack('<4sII', payload[:12]) != (b'glTF', 2, len(payload))):
        raise ValueError('Invalid GLB header/length; refusing to publish the mesh')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent,
                                         prefix='.' + destination.name, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fuse(run, voxel):
    started = time.monotonic()
    report = json.loads((run / "run.json").read_text())
    rows = json.loads((run / "optimized_cameras.json").read_text())["cameras"]
    confidence_policy = report.get("dense_confidence_policy", "da3_relative")
    if confidence_policy not in ("da3_relative", "triangulation_valid"):
        raise ValueError("Unknown depth confidence policy: " + confidence_policy)
    by_name = {row["name"]: i for i, row in enumerate(rows)}
    sparse = json.loads((run / "sparse_depth_samples.json").read_text())
    sparse_z = np.array([p[2] for values in sparse.values() for p in values])
    depth_limit = float(np.percentile(sparse_z, 99) * 2)
    if not np.isfinite(depth_limit) or depth_limit <= 0:
        raise RuntimeError("No positive native depth for fusion bounds")

    @lru_cache(maxsize=24)
    def load(index):
        with np.load(run / "depth" / f"{index:06d}.npz") as data:
            depth = data["depth"].copy().astype(np.float32)
            conf = data["confidence"]
            image = data["image"].copy().astype(np.uint8)
            k, ext = data["intrinsics"].copy(), data["world_to_camera"].copy()
        np.testing.assert_allclose(ext, rows[index]["world_to_camera"], atol=1e-5)
        confident = conf > .75 * np.mean(conf) if confidence_policy == "da3_relative" else conf == 1
        valid = np.isfinite(depth) & (depth > 0) & (depth < depth_limit) & confident
        depth[~valid] = 0
        return depth, image, k, ext

    volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=3 * voxel,
                 color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    counts, audits = [], []
    for i, row in enumerate(rows):
        depth, image, k, ext = load(i)
        # Native sparse covisibility proposes neighbours; raster geometry must
        # independently verify every surface. Chronology only supplements candidates.
        neighbours = list(dict.fromkeys([by_name[name] for name in row["neighbours"] if name in by_name]
                          + [j for delta in (1, -1, 2, -2, 3, -3) if 0 <= (j := i + delta) < len(rows)]))[:8]
        support = np.zeros(depth.shape, np.uint8)
        conflicts = np.zeros(depth.shape, np.uint8)
        for j in neighbours:
            other, _, other_k, other_ext = load(j)
            good, free_space = consistent_pixels(depth, k, ext, other, other_k, other_ext, 2 * voxel)
            support += good
            conflicts += free_space
        valid = (depth > 0) & (support >= 2) & (conflicts < 2)
        filtered = np.where(valid, depth, 0).astype(np.float32)
        counts.append({"name": row["original"], "before": int((depth > 0).sum()), "after": int(valid.sum()),
                       "neighbours": [rows[j]["original"] for j in neighbours]})
        h, w = depth.shape
        samples = np.asarray(sparse[row["name"]])
        if len(samples):
            xy = samples[:, :2] * [w / row["width"], h / row["height"]] - .5
            predicted = cv2.remap(depth, xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32), cv2.INTER_NEAREST).reshape(-1)
            ok = predicted > 0
            if ok.sum() >= 20:
                ratio = predicted[ok] / samples[ok, 2]
                audits.append({"name": row["original"], "samples": int(ok.sum()),
                               "depth_to_sparse_median": float(np.median(ratio)),
                               "relative_error_median": float(np.median(np.abs(ratio - 1)))})
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(image)),
                o3d.geometry.Image(filtered), depth_scale=1., depth_trunc=depth_limit, convert_rgb_to_intensity=False)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        volume.integrate(rgbd, intrinsic, ext.astype(np.float64))
        if i % 20 == 0:
            print(f"Fused {i + 1}/{len(rows)}; accepted {valid.sum()}/{depth.size} pixels", flush=True)
    surface = volume.extract_triangle_mesh()
    surface.remove_degenerate_triangles()
    surface.remove_duplicated_triangles()
    surface.remove_unreferenced_vertices()
    if not len(surface.triangles):
        raise RuntimeError("Consistency-filtered TSDF yielded no surface")
    check_glb_capacity(len(surface.vertices), len(surface.triangles))
    surface.compute_vertex_normals()
    camera_view = camera_view_export(run, rows, report)
    transform, upright = np.asarray(camera_view['glb_from_world']), camera_view['upright']
    surface.transform(transform)
    o3d.io.write_triangle_mesh(str(run / "mesh.ply"), surface)
    srgb = np.asarray(surface.vertex_colors)
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    mesh = trimesh.Trimesh(vertices=np.asarray(surface.vertices), faces=np.asarray(surface.triangles),
                           vertex_colors=np.column_stack([np.rint(linear * 255).astype(np.uint8),
                                                          np.full(len(linear), 255, np.uint8)]), process=False)
    export_glb_atomic(mesh, run / "primary.glb")
    write_json(run / "cameras.json", camera_view)
    write_json(run / "upright.json", {**upright, "glb_from_world": transform.tolist()})
    write_json(run / "consistency.json", counts)
    write_json(run / "sparse_depth_audit.json", audits)
    fusion = {"method": "cross-view-consistent Open3D TSDF", "device": "cpu", "voxel_size": voxel,
              "sdf_truncation": 3 * voxel, "depth_limit": depth_limit, "depth_limit_rule": "2 * 99th percentile of native sparse axial depths",
              "filter": {"confidence": "> 0.75 * per-image mean" if confidence_policy == "da3_relative" else "valid robust triangulation (binary); >=4 inlier source views",
                         "minimum_other_views": 2,
                         "maximum_free_space_conflicts": 1, "depth_tolerance": "0.03 * depth + 2 voxels", "roundtrip_pixels": 2},
              "processed_frames": len(rows), "frames_with_depth": sum(row["after"] > 0 for row in counts),
              "accepted_depth_pixels": sum(row["after"] for row in counts),
              "candidate_depth_pixels": sum(row["before"] for row in counts),
              "vertices": len(mesh.vertices), "triangles": len(mesh.faces), "bounds": mesh.bounds.tolist(),
              "seconds": round(time.monotonic() - started, 3), "mesh_sha256": sha256(run / "primary.glb")}
    write_json(run / "fusion.json", fusion)
    report = json.loads((run / "run.json").read_text())
    report.update(mesh="primary.glb", cameras="cameras.json", fusion=fusion, upright=upright)
    write_json(run / "run.json", report)
    print(json.dumps(fusion, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--voxel", type=float, default=.04)
    args = cli.parse_args()
    fuse(args.run.resolve(), args.voxel)
