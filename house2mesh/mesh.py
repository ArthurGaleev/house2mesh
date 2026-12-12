"""Export a raw baseline mesh and its cameras without pretending components are aligned."""
import numpy as np
import pycolmap as pc
import trimesh

from .inputs import sha256, write_json


def export_component(model_path, surface, destination, rows):
    model = pc.Reconstruction(model_path)
    cameras_by_name = {image.name: image for image in model.images.values() if image.has_pose}
    names = [row["image"] for row in rows if row["image"] in cameras_by_name]
    if not names:
        raise ValueError("No registered camera in this component.")
    first = cameras_by_name[names[0]]
    transform = np.eye(4)
    transform[:3] = first.cam_from_world().matrix()
    # First-camera origin; image up is +Y, viewing direction -Z. This is not gravity.
    transform = np.diag([1., -1., -1., 1.]) @ transform
    mesh = trimesh.load(surface, force="mesh", process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Mesh has no faces or contains non-finite vertices.")
    mesh.apply_transform(transform)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(destination, file_type="glb")
    source_names = {row["image"]: row["name"] for row in rows}
    cameras = []
    for name in names:
        image = cameras_by_name[name]
        camera = model.camera(image.camera_id)
        c2w = np.eye(4)
        c2w[:3] = image.cam_from_world().inverse().matrix()
        cameras.append({"image": source_names[name], "camera_model": camera.model_name,
                        "size": [camera.width, camera.height], "params": camera.params.tolist(),
                        "world_from_camera": (transform @ c2w).tolist()})
    write_json(destination.with_suffix(".cameras.json"), {
        "scale": "arbitrary; independent per component", "glb_from_sfm": transform.tolist(),
        "world_axes": "first camera at origin; image up +Y; view direction -Z; gravity unknown",
        "camera_axes": "COLMAP: +X right, +Y down, +Z forward",
        "cameras": cameras})
    return {"triangles": len(mesh.faces), "vertices": len(mesh.vertices),
            "sha256": sha256(destination), "camera_count": len(cameras)}
