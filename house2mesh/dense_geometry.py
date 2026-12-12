"""Coordinate checks shared by conditioned depth fusion and its small tests."""
import cv2
import json
from pathlib import Path
import numpy as np


def consistent_pixels(depth, k, w2c, source_depth, source_k, source_w2c, absolute_tolerance, relative_tolerance=.03):
    """Return agreement and observed free-space conflicts with one other view.

    All poses are OpenCV world-to-camera, depths are axial z in one scale, and
    intrinsics use integer raster centres. Occlusion behind a source surface
    is unknown evidence, not a free-space contradiction.
    """
    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    points = (pixels @ np.linalg.inv(k).T) * depth[..., None]
    transform = source_w2c @ np.linalg.inv(w2c)
    source_points = points @ transform[:3, :3].T + transform[:3, 3]
    z = source_points[..., 2]
    projected = source_points @ source_k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = projected[..., :2] / projected[..., 2:]
    uv = np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1).astype(np.float32)
    sampled = cv2.remap(source_depth, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    known = cv2.remap((source_depth > 0).astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > .999
    known &= (z > 0) & (depth > 0)
    tolerance = absolute_tolerance + relative_tolerance * np.maximum(sampled, z)
    close = known & (np.abs(z - sampled) <= tolerance)
    source_rays = np.concatenate([uv, np.ones((h, w, 1), np.float32)], axis=-1) @ np.linalg.inv(source_k).T
    inverse = np.linalg.inv(transform)
    back = (source_rays * sampled[..., None]) @ inverse[:3, :3].T + inverse[:3, 3]
    back_pixels = back @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.linalg.norm(back_pixels[..., :2] / back_pixels[..., 2:] - pixels[..., :2], axis=-1)
    return close & (error <= 2.), known & (z < sampled - tolerance)


def upright_transform(poses, camera_verticals):
    """Robust consensus of pre-existing signed per-camera verticals; no pose fit."""
    candidates = np.asarray([poses[name][:3, :3] @ np.asarray(up) for name, up in camera_verticals.items() if name in poses])
    if len(candidates) < 3:
        raise ValueError("Fewer than three registered bootstrap verticals")
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(candidates @ candidates.T, -1, 1)))
    anchor = np.argmax((angles < 15).sum(axis=1))
    inliers = angles[anchor] < 15
    if inliers.sum() < max(3, len(candidates) / 2):
        raise ValueError("Bootstrap verticals have no majority within 15 degrees")
    up = candidates[inliers].mean(axis=0)
    up /= np.linalg.norm(up)
    deviations = np.degrees(np.arccos(np.clip(candidates @ up, -1, 1)))
    first = next(iter(poses.values()))
    front = -first[:3, 2]
    front = front - up * np.dot(front, up)
    if np.linalg.norm(front) < .1:
        front = first[:3, 0] - up * np.dot(first[:3, 0], up)
    front /= np.linalg.norm(front)
    right = np.cross(up, front)
    transform = np.eye(4)
    transform[:3, :3] = np.stack([right, up, front])
    origin = np.median([pose[:3, 3] for pose in poses.values()], axis=0)
    transform[:3, 3] = -transform[:3, :3] @ origin
    return transform, {"source": "native GeoCalib bootstrap consensus", "registered_samples": len(candidates),
                       "inliers": int(inliers.sum()), "agreement_degrees": deviations.tolist(),
                       "world_up": up.tolist(), "up": [0, 1, 0], "front": [0, 0, 1],
                       "geometry_changed": "one shared rigid transform of mesh and cameras; scale preserved"}


def camera_view_export(run, rows, report):
    """Build the shared mesh/camera viewing frame without requiring a mesh."""
    poses = {row["name"]: np.linalg.inv(np.asarray(row["world_to_camera"])) for row in rows}
    try:
        bootstrap = json.loads((run / "bootstrap_verticals.json").read_text())
        transform, upright = upright_transform(poses, dict(zip(bootstrap["images"], bootstrap["up_camera"])))
    except (OSError, ValueError) as error:
        transform = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(next(iter(poses.values())))
        upright = {"source": "camera axes; manual export/viewer alignment required", "reason": str(error)}
    reference = report.get("inherited_viewing_reference")
    reference_run = report.get("viewing_reference_run", report.get("reused_from"))
    if "up" not in upright and reference and reference.get("reference_image") and reference_run:
        old = json.loads((Path(reference_run) / "cameras.json").read_text())
        name = reference["reference_image"]
        previous_by_name = {c["name"]: c for c in old["cameras"]}
        current = next((row for row in rows if row["original"] == name), None)
        if current is None:
            current = next((row for row in rows if row["original"] in previous_by_name), None)
        if current is None:
            upright['reference_transfer'] = 'No shared source camera; independent group retains camera axes'
        else:
            previous = previous_by_name[current["original"]]
            rotation = (transform @ poses[current["name"]])[:3, :3] @ np.asarray(previous["world_from_camera"])[:3, :3].T
            upright = {**upright, **{key: reference[key] for key in ("source", "reference_image", "evidence", "geometry_changed") if key in reference},
                       "inherited_from": reference_run, "transfer_image": current["original"]}
            for direction in ("up", "front"):
                value = rotation @ np.asarray(reference[direction])
                upright[direction] = (value / np.linalg.norm(value)).tolist()
    return {"glb_from_world": transform.tolist(), "camera_axes": "OpenCV: x right, y down, z forward",
            "upright": upright,
            "cameras": [{"name": row["original"], "world_from_camera": (transform @ poses[row["name"]]).tolist()} for row in rows]}
