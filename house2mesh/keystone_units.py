"""Optional, explicit meshing units from a saved control; never an optimizer input."""
import json
import numpy as np

from .inputs import sha256, write_json


def freeze_reference(source, out, report):
    source = source.resolve()
    old = json.loads((source / "run.json").read_text())
    if old["status"] not in ("completed", "cameras_exported") or not old["method"].startswith("Keystone"):
        raise ValueError("Meshing reference must be a completed Keystone run")
    if old["status"] == "cameras_exported":
        from .camera_export import check_camera_export
        check_camera_export(source, old)
    for key in ("input_sequence_sha256", "input_content_sha256"):
        if old[key] != report[key]:
            raise ValueError(f"Meshing reference differs in {key}")
    images = lambda r: {k: v for k, v in r.get("input_artifacts_sha256", {}).items() if k.startswith("inputs/")}
    reference_images = images(old)
    if old["status"] == "cameras_exported" and not reference_images:
        # Legacy camera-only exports seal their frame map but keep prepared pixels
        # linked to the source. Check those bytes rather than assuming provenance.
        rows = json.loads((source / "frame_map.json").read_text())
        reference_images = {row["image"]: sha256(source / row["image"]) for row in rows}
    if not images(report) or reference_images != images(report):
        raise ValueError("Meshing reference has different prepared images")
    order = [r["image"].removeprefix("inputs/") for r in json.loads((out / "frame_map.json").read_text())]
    if order != [r["image"].removeprefix("inputs/") for r in json.loads((source / "frame_map.json").read_text())]:
        raise ValueError("Meshing reference chronology differs")
    path = source / "optimized_cameras.json"
    digest = sha256(path)
    centres = {}
    for row in json.loads(path.read_text())["cameras"]:
        pose = np.asarray(row["world_to_camera"], dtype=float)
        centre = -pose[:3, :3].T @ pose[:3, 3]
        if not np.isfinite(centre).all() or row["name"] in centres or row["name"] not in order:
            raise ValueError("Invalid meshing reference camera")
        centres[row["name"]] = centre.tolist()
    if sha256(path) != digest:
        raise ValueError("Meshing reference changed while reading")
    reference = {"source_run": str(source), "source_commit": old["source_commit"],
                 "source_cameras_sha256": digest, "source_voxel": old["config"]["voxel"],
                 "order": order, "centres": centres,
                 "rule": "median reference/native length ratio of shared consecutive manifest steps; one global export scale"}
    write_json(out / "meshing_reference.json", reference)
    report["meshing_reference"] = {k: v for k, v in reference.items() if k not in ("order", "centres")}
    report["input_artifacts_sha256"]["meshing_reference.json"] = sha256(out / "meshing_reference.json")


def step_scale(centres, reference):
    """Use actual adjacent manifest entries, never bridge missing cameras or edit poses."""
    target = reference["centres"]
    names, ratios = [], []
    for a, b in zip(reference["order"][:-1], reference["order"][1:]):
        if not all(n in centres and n in target for n in (a, b)):
            continue
        x = float(np.linalg.norm(np.asarray(centres[a]) - centres[b]))
        y = float(np.linalg.norm(np.asarray(target[a]) - target[b]))
        if not np.isfinite([x, y]).all():
            raise ValueError("Nonfinite camera baseline in meshing units")
        if x > 0 and y > 0:
            names.append([a, b])
            ratios.append(y / x)
    if len(ratios) < 3:
        raise ValueError("Fewer than three shared nonzero consecutive camera steps")
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid camera-step meshing scale")
    return scale, {"estimator": reference["rule"], "source_run": reference["source_run"],
                   "shared_steps": len(ratios), "step_pairs": names,
                   "scale_ratios_p05_p50_p95": np.percentile(ratios, [5, 50, 95]).tolist(),
                   "scaled_native_over_reference_median": float(np.median(scale / np.asarray(ratios))),
                   "local_shape_or_outlier_correction": False}
