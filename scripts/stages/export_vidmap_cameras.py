"""Export optimized native cameras without interpolation, rescaling, or pose edits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np
import pycolmap

from house2mesh.inputs import write_json


def export(run, model=None, method="VidMap", selected=None, minimum_cameras=3):
    rec = pycolmap.Reconstruction(model or run / "vidmap/rec")
    frame_map = json.loads((run / "frame_map.json").read_text())
    by_name = {row["image"].removeprefix("inputs/"): row for row in frame_map}
    images = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
    if len(images) < minimum_cameras:
        raise RuntimeError("Too few optimized cameras for this export")
    cameras, sparse = [], {}
    point_images = {pid: [e.image_id for e in point.track.elements] for pid, point in rec.points3D.items()}
    registered = {im.image_id for im in images}
    name_by_id = {im.image_id: im.name for im in images}
    for image in images:
        row = by_name[image.name]
        camera = rec.cameras[image.camera_id]
        if camera.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise RuntimeError(f"Dense export requires explicit undistortion for {camera.model_name}")
        w2c = np.eye(4)
        w2c[:3] = image.cam_from_world().matrix()
        covisible, samples = Counter(), []
        for observation in image.points2D:
            if not observation.has_point3D():
                continue
            pid = observation.point3D_id
            point = rec.points3D[pid]
            xyz = w2c[:3, :3] @ point.xyz + w2c[:3, 3]
            if xyz[2] > 0:
                samples.append([*observation.xy, float(xyz[2])])
            covisible.update(j for j in point_images[pid] if j != image.image_id and j in registered)
        k = camera.calibration_matrix()
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.isfinite(w2c).all():
            raise RuntimeError("Invalid optimized camera: " + image.name)
        np.testing.assert_allclose(w2c[:3, :3] @ w2c[:3, :3].T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(w2c[:3, :3]), 1., atol=1e-6)
        cameras.append({**row, "name": image.name, "image_id": image.image_id,
                        "width": camera.width, "height": camera.height,
                        "camera_model": camera.model_name, "intrinsics_colmap": k.tolist(),
                        "world_to_camera": w2c.tolist(),
                        "neighbours": [name_by_id[j] for j, count in covisible.most_common(12)],
                        "sparse_observations": len(samples)})
        sparse[image.name] = samples
    write_json(run / "optimized_cameras.json", {
        "convention": "OpenCV world-to-camera; COLMAP half-integer pixel centres; axial z depth",
        "scale": f"native {method} optimization units; not verified metres",
        "cameras": cameras})
    write_json(run / "sparse_depth_samples.json", sparse)
    # Database is the finalized frontend boundary, not an inferred frame count.
    if selected is None:
        database = run / "vidmap/mapper_inputs/database_complete.db"
        if not database.is_file():
            raise FileNotFoundError("Missing finalized native database: " + str(database))
        # Keep the certified frontend artifact byte-identical.
        db = sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            selected = [row[0] for row in db.execute("SELECT name FROM images ORDER BY name")]
        finally:
            db.close()
    optimized_names = {im.name for im in images}
    coverage = {"eligible": len(frame_map), "automatic_keyframes": len(selected),
                "optimized_cameras": len(images), "sparse_points": rec.num_points3D(),
                "selected_names": selected,
                "registered_originals": [row["original"] for row in cameras],
                "selected_but_unregistered": [n for n in selected if n not in optimized_names],
                "not_selected_originals": [r["original"] for r in frame_map if r["image"].removeprefix("inputs/") not in selected],
                "interpolated_cameras": 0}
    write_json(run / "coverage.json", coverage)
    report = json.loads((run / "run.json").read_text())
    report.update(registered_inputs=len(images), automatic_keyframes=len(selected),
                  coverage={k: v for k, v in coverage.items() if not isinstance(v, list)})
    write_json(run / "run.json", report)
    print(json.dumps(report["coverage"], indent=2))


def seal_vidmap_cameras(run):
    """Export the same viewing frame as fusion and bind the native Keystone seed."""
    from house2mesh.camera_export import seal_camera_export
    from house2mesh.dense_geometry import camera_view_export

    report = json.loads((run / "run.json").read_text())
    rows = json.loads((run / "optimized_cameras.json").read_text())["cameras"]
    view = camera_view_export(run, rows, report)
    write_json(run / "cameras.json", view)
    write_json(run / "upright.json", {**view["upright"], "glb_from_world": view["glb_from_world"]})
    write_json(run / "dense_alignment.json", {"type": "native VidMap coordinates", "scale": 1.0,
                                              "rotation": np.eye(3).tolist(), "translation": [0., 0., 0.]})
    write_json(run / "component_plan.json", [
        {"id": 0, "run": ".", "name": "Main reconstruction", "placement": "native camera frame",
         "camera_count": len(rows), "model_exports": ["vidmap/rec"]}])
    report["upright"] = view["upright"]
    write_json(run / "run.json", report)
    seal_camera_export(run, evidence=("coverage.json",))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--camera-only", action="store_true")
    args = cli.parse_args()
    root = args.run.resolve()
    export(root)
    if args.camera_only:
        seal_vidmap_cameras(root)
