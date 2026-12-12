"""Native Keystone stages with progress and resumable, identity-bound LoMa caches."""
import argparse
from copy import deepcopy
from contextlib import nullcontext
import gc
import json
import logging
import os
from pathlib import Path
import time

import h5py
import numpy as np
import pycolmap
import torch

from convert_colmap_model import read_model
from keystone.config import Config
from keystone.datasets import Scene, read_scene
from keystone.io import ResultFile, write_cameras
from keystone.refinement import refine_scene
from run_matching import scene_pairs
from house2mesh.inputs import sha256, write_json

LOG = logging.getLogger(__name__)


def initial_cameras(run, config, scene):
    if json.loads((run / "run.json").read_text()).get("initializer") == "solv3r":
        from house2mesh.solv3r import initialize
        return initialize(run, config, scene)
    model = pycolmap.Reconstruction(run / "initial/sparse")
    poses, intrinsics, _ = read_model(scene, model)
    registered = np.isfinite(poses).all(axis=(1, 2))
    by_name = {name: i for i, name in enumerate(scene.image_names)}
    for image in model.images.values():
        if not image.has_pose:
            continue
        index = by_name[image.name]
        ext = np.vstack([image.cam_from_world().matrix(), [0, 0, 0, 1]])
        np.testing.assert_allclose(poses[index] @ ext, np.eye(4), atol=1e-9)
        np.testing.assert_allclose(intrinsics[index], model.cameras[image.camera_id].calibration_matrix(), atol=1e-9)
    with ResultFile(config.ff_path("colmap"), dataset=config.dataset, model="colmap") as result:
        if not result.has_scene(scene):
            with result.scene(scene) as group:
                # Estimated initializer intrinsics stay refinable, not supplied calibration.
                write_cameras(group, poses, intrinsics, scene.image_sizes, source="colmap")
        group = result.file["scenes/scene"]
        np.testing.assert_allclose(group["cam_poses"][:], poses, atol=2e-6, rtol=2e-6, equal_nan=True)
        np.testing.assert_array_equal(np.isfinite(group["cam_poses"][:]).all(axis=(1, 2)), registered)
        assert "input_intrinsics" not in group
    audit = {"eligible": len(scene.image_names), "initial_registered": int(registered.sum()),
             "missing_initial_names": [n for n, ok in zip(scene.image_names, registered) if not ok],
             "pose_inverse_roundtrip": True, "intrinsics_unchanged": True,
             "unregistered_poses_remain_nan": True, "calibration_fixed": False,
             "initial_model_sha256": {p.name: sha256(p) for p in (run / "initial/sparse").glob("*.bin")}}
    write_json(run / "initialization_check.json", audit)
    LOG.info("Initial cameras: %d/%d; missing poses remain NaN", registered.sum(), len(registered))


def retrieval_pairs(config, scene):
    # Use the upstream descriptor/preprocessing unchanged; add per-image progress.
    from keystone.models.megaloc import MegaLoc
    original = MegaLoc.describe

    def describe(model, paths):
        started = time.monotonic()
        descriptors = []
        for i, path in enumerate(paths):
            descriptors.append(original(model, [path])[0])
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(paths):
                LOG.info("Retrieval %d/%d, %.2f s/image", i + 1, len(paths), (time.monotonic() - started) / (i + 1))
        return np.stack(descriptors)

    MegaLoc.describe = describe
    try:
        pairs = scene_pairs(config, scene)
    finally:
        MegaLoc.describe = original
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    write_json(config.output / "pairs.json", pairs)
    LOG.info("Native sequence pairing: %d images, %d pairs; chunk 60, retrieval 20", len(scene.image_names), len(pairs))


def match_cached(model, scene, group, pairs, cache):
    """Same extract/match calls and HDF5 schema as native match_scene; checkpoint only."""
    cache.mkdir(parents=True, exist_ok=True)
    features = []
    start = time.monotonic()
    for i, path in enumerate(scene.image_paths):
        saved = cache / f"{i:06d}.pt"
        if saved.is_file():
            pixels, keypoints, descriptors = torch.load(saved, map_location="cpu", weights_only=True)
            pixels = pixels.numpy()
        else:
            pixels, keypoints, descriptors = model.extract(path)
            temporary = saved.with_suffix(".partial")
            torch.save((torch.from_numpy(pixels), keypoints, descriptors), temporary)
            temporary.replace(saved)
        if (not np.isfinite(pixels).all() or pixels.shape != (4096, 2)
                or not torch.isfinite(keypoints).all() or not torch.isfinite(descriptors).all()):
            raise RuntimeError(f"Invalid native LoMa features for {path.name}")
        key = f"features/{i}/feats"
        if key not in group:
            group.create_dataset(key, data=pixels, compression="lzf")
        else:
            np.testing.assert_array_equal(group[key][:], pixels)
        features.append((keypoints, descriptors))
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(scene.image_names):
            group.file.flush()
            LOG.info("Features %d/%d, %.2f s/image", i + 1, len(scene.image_names), (time.monotonic() - start) / (i + 1))
    if "original_image_sizes" not in group:
        group.create_dataset("original_image_sizes", data=scene.image_sizes, dtype="int32")
    start, computed = time.monotonic(), 0
    for index, (i, j) in enumerate(pairs):
        key = f"matches/{i}_{j}"
        if key in group and group[key].attrs.get("complete", False):
            continue
        if key in group:
            del group[key]
        matches = model.match(features[i][0], features[j][0], features[i][1], features[j][1])
        if matches.ndim != 2 or matches.shape[1] != 2 or (len(matches) and matches.max() >= 4096):
            raise RuntimeError("Invalid native LoMa match indices")
        pair = group.create_group(key)
        pair.attrs["image_indices"] = (i, j)
        pair.create_dataset("matches", data=matches, compression="lzf")
        pair.attrs["complete"] = True
        computed += 1
        if computed == 1 or computed % 50 == 0 or index + 1 == len(pairs):
            group.file.flush()
            rate = (time.monotonic() - start) / computed
            LOG.info("Matches %d/%d, %.2f s/pair, matching ETA %.1f h", index + 1, len(pairs), rate, rate * (len(pairs) - index - 1) / 3600)


def matching(run, config, scene):
    from keystone.models.loma import LoMa
    pairs = json.loads((config.output / "pairs.json").read_text())
    with h5py.File(config.matches_path, "a") as result:
        group = result.require_group("scenes/scene")
        if "image_names" not in group:
            group.create_dataset("image_names", data=scene.image_names, dtype=h5py.string_dtype("utf-8"))
            group.attrs["complete"] = False
        elif tuple(group["image_names"].asstr()[:]) != scene.image_names:
            raise ValueError("Saved matches belong to another image order")
        if not group.attrs.get("complete", False):
            torch.manual_seed(42)
            match_cached(LoMa(), scene, group, pairs, config.output / "features")
            group.attrs["complete"] = True


def supported_model(native, report, minimum_cameras=3):
    """Keep constrained cameras for dense export; preserve the native model unchanged."""
    if not report["refined"]:
        raise RuntimeError("Native Keystone retained no points; saved model is only the initialization")
    connected = set().union(*map(set, report["component_image_ids"]))
    registered = set(native.reg_image_ids())
    supported, excluded = set(), []
    for image_id in sorted(registered):
        image = native.images[image_id]
        if image.num_points3D > 0:
            if image_id not in connected:
                raise RuntimeError("A retained point track lies outside the verified component")
            supported.add(image_id)
        else:
            excluded.append({"image_id": image_id, "name": image.name,
                             "verified_graph_connected": image_id in connected,
                             "retained_3d_observations": 0,
                             "reason": "no surviving triangulated observations" if image_id in connected
                             else "no verified graph connection"})
    if len(supported) < minimum_cameras:
        raise RuntimeError(f"Fewer than {minimum_cameras} constrained cameras remain for reconstruction")
    model = deepcopy(native)
    for row in excluded:
        model.deregister_frame(model.images[row["image_id"]].frame_id)
    if set(model.reg_image_ids()) != supported or model.num_points3D() != native.num_points3D():
        raise RuntimeError("Removing unsupported poses changed constrained geometry")
    for image_id in supported:
        np.testing.assert_array_equal(model.images[image_id].cam_from_world().matrix(),
                                      native.images[image_id].cam_from_world().matrix())
    # A verified image-pair edge may have no surviving triangulated tracks.
    # Only actual retained 3D observations couple the gauges of the final cameras.
    parents = {i: i for i in supported}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for point in model.points3D.values():
        ids = [e.image_id for e in point.track.elements]
        for i in ids[1:]:
            parents[root(i)] = root(ids[0])
    components = {}
    for i in supported:
        components.setdefault(root(i), []).append(i)
    components = sorted((sorted(ids) for ids in components.values()), key=lambda ids: (-len(ids), ids[0]))
    audit = {"native_registered_cameras": len(registered),
             "connected_registered_cameras": len(registered & connected),
             "supported_cameras": len(supported), "excluded_cameras": excluded,
             "unregistered_image_names": report.get('unregistered_names',
                 sorted(im.name for im in native.images.values() if not im.has_pose)),
             "retained_track_components": components,
             "export_rule": "retained 3D observations; separate meshes for independent track components",
             "supported_poses_unchanged": True, "sparse_points_unchanged": True,
             "native_model_preserved": True}
    return model, audit


def component_copy(native, image_ids):
    """Copy one final track component without inventing connections to other groups."""
    keep = set(image_ids)
    model = deepcopy(native)
    for point_id, point in list(model.points3D.items()):
        track_ids = {e.image_id for e in point.track.elements}
        if not track_ids <= keep:
            if track_ids & keep:
                raise RuntimeError("Component split would cut a retained 3D track")
            model.delete_point3D(point_id)
    for image_id in set(model.reg_image_ids()) - keep:
        model.deregister_frame(model.images[image_id].frame_id)
    if set(model.reg_image_ids()) != keep:
        raise RuntimeError("Component extraction changed the selected cameras")
    for i in keep:
        np.testing.assert_array_equal(model.images[i].cam_from_world().matrix(), native.images[i].cam_from_world().matrix())
    return model


def refine_with_rounds(cameras, matches, config, rounds, coordinates="native"):
    """Select rounds and explicit coordinates, preserving native inner solver settings."""
    from keystone import refinement as native

    if rounds < 1:
        raise ValueError("Require at least one refinement round")
    if coordinates not in ("native", "conditioned"):
        raise ValueError("Unknown refinement coordinate mode")
    previous = native.NUM_ROUNDS
    native.NUM_ROUNDS = rounds
    settings = {k: v for k, v in vars(native).items() if k.isupper() and isinstance(v, (int, float, str, bool))}
    LOG.info("Native refinement settings: %s", json.dumps(settings, sort_keys=True))
    try:
        solver = refine_scene
        if coordinates == "conditioned":
            from house2mesh.keystone_conditioning import refine_scene as solver
        rec, report = solver(cameras, matches, config.camera_model,
                             config.shared_camera, config.refine_principal_point)
    finally:
        native.NUM_ROUNDS = previous
    report.update(outer_rounds=rounds, native_settings=settings, refinement_coordinates=coordinates)
    return rec, report


def refinement(run, config):
    metadata = json.loads((run / "run.json").read_text())
    rounds = metadata.get("config", {}).get("refinement_rounds", 5)
    coordinates = metadata.get("config", {}).get("refinement_coordinates", "native")
    from house2mesh.keystone_audit import observe_refinement
    audit = observe_refinement(run / "refinement_audit.json") if metadata.get("config", {}).get("matcher") == "RoMa-Omega" else nullcontext()
    with h5py.File(config.ff_path(metadata.get("initializer", "colmap"))) as cameras, h5py.File(config.matches_path) as matches, audit:
        if not matches["scenes/scene"].attrs.get("complete", False):
            raise RuntimeError("Matching is incomplete")
        if metadata.get('initialization', {}).get('model') == 'gluemap':
            from house2mesh.keystone_components import POLICY, refine_components
            if metadata['config'].get('initial_component_handling') != POLICY:
                raise ValueError('Prepare a new GLUEMAP run with independent component handling')
            rec, report = refine_components(run, cameras['scenes/scene'], matches['scenes/scene'],
                                           config, rounds, coordinates, refine_with_rounds, supported_model)
        else:
            rec, report = refine_with_rounds(cameras["scenes/scene"], matches["scenes/scene"], config, rounds, coordinates)
    report.update(registered=rec.num_reg_images(), cameras=rec.num_cameras())
    write_json(run / "refinement.json", report)
    dest = config.output / "sparse"
    dest.mkdir(exist_ok=True)
    rec.write_binary(dest)
    _, support = supported_model(rec, report)
    write_json(run / "pose_support.json", support)
    LOG.info("Refined %d constrained cameras; %d unsupported native poses retained only in raw output; %d points, %.3f px mean reprojection",
             support["supported_cameras"], len(support["excluded_cameras"]), rec.num_points3D(), report["mean_reprojection_error"])


def export_cameras(run, config, scene):
    raw = pycolmap.Reconstruction(config.output / "sparse")
    native, support = supported_model(raw, json.loads((run / "refinement.json").read_text()))
    frame_map = json.loads((run / "frame_map.json").read_text())
    originals = {row["image"].removeprefix("inputs/"): row["original"] for row in frame_map}
    for row in support["excluded_cameras"]:
        row["original"] = originals[row["name"]]
    support['unregistered_originals'] = [originals[n] for n in support['unregistered_image_names']]
    write_json(run / "pose_support.json", support)
    unit_reference = run / "initial/dense-reference"
    initial_model = pycolmap.Reconstruction(unit_reference if unit_reference.exists() else run / "initial/sparse")
    parent = json.loads((run / "run.json").read_text())
    initial = json.loads((run / "initialization_check.json").read_text())
    registration = None
    if parent['config'].get('initial_component_handling'):
        registration = json.loads((run / 'component_registration.json').read_text())
        if not registration['complete']:
            raise ValueError('Independent registration branches are not complete')
    plan = []
    point_count = 0
    for index, ids in enumerate(support["retained_track_components"]):
        component = component_copy(native, ids)
        point_count += component.num_points3D()
        names = sorted(component.images[i].name for i in ids)
        item = {"id": index, "run": "." if index == 0 else f"components/{index}",
                "name": "Main connected reconstruction" if index == 0 else f"Unplaced group {index}",
                "camera_count": len(ids), "sparse_points": component.num_points3D(),
                "names": names, "placement": "independent; not joined to other components"}
        reference_model = initial_model
        if registration is not None:
            branches = [b for b in registration['branches'] if set(names) & set(b.get('supported_names', []))]
            if len(branches) != 1 or not set(names) <= set(branches[0]['supported_names']):
                raise ValueError('A final component crosses independent registration gauges')
            branch = branches[0]
            seed = set(branch['recipe']['seed_names'])
            reference_model = component_copy(initial_model,
                [i for i in initial_model.reg_image_ids() if initial_model.images[i].name in seed])
            item['registration_seed_component'] = branch['recipe']['seed_component']
        plan.append(item)
        if index == 0:
            export_component(run, config, scene, component, reference_model, support)
            continue
        child = run / item["run"]
        child.mkdir(parents=True, exist_ok=True)
        if not (child / "inputs").exists():
            (child / "inputs").symlink_to(os.path.relpath(run / "inputs", child), target_is_directory=True)
        child_rows = [r for r in frame_map if r["image"].removeprefix("inputs/") in set(names)]
        write_json(child / "frame_map.json", child_rows)
        missing = [n for n in initial["missing_initial_names"] if n in names]
        write_json(child / "initialization_check.json", {"initial_registered": len(names) - len(missing),
                   "missing_initial_names": missing, "parent_check": "../../initialization_check.json"})
        write_json(child / "run.json", {"method": parent["method"], "status": "prepared", "quality": "unreviewed",
                   "unique_inputs": len(ids), "config": parent["config"], "device": parent["device"],
                   "camera_export_only": parent.get("camera_export_only", False),
                   "parent_run": str(run), "sources": parent["sources"], "reused_from": parent["reused_from"],
                   "inherited_viewing_reference": parent.get("inherited_viewing_reference"),
                   "result_note": item["placement"]})
        child_config = Config(dataset="house", root=child / "inputs", output=child / "keystone")
        (child_config.output / "sparse").mkdir(parents=True, exist_ok=True)
        component.write_binary(child_config.output / "sparse")
        if len(ids) < 3 and not parent.get("camera_export_only"):
            item["dense_status"] = "sparse_only_fewer_than_three_cameras"
            continue
        child_support = {**support, "native_registered_cameras": len(ids), "supported_cameras": len(ids),
                         "excluded_cameras": [], "retained_track_components": [ids]}
        export_component(child, child_config, Scene("scene", child / "inputs", tuple(names)),
                         component, reference_model, child_support)
    if point_count != native.num_points3D():
        raise RuntimeError("Component export lost or duplicated native sparse points")
    write_json(run / "component_plan.json", plan)
    LOG.info("Dense export: %s cameras in independent groups; %d unsupported poses kept only in native output",
             [p["camera_count"] for p in plan], len(support["excluded_cameras"]))


def dense_unit_similarity(x, y):
    """Fit units without letting one exploded camera shrink the entire mesh.

    This conservative leverage guard affects the fit only. Every native camera
    and point, including outliers, still receives the same positive similarity.
    Ordinary layout differences are deliberately not trimmed by residual size.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError("Need at least three paired camera centres")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite camera centre in unit alignment")
    keep = np.ones(len(x), dtype=bool)
    for centres in (x, y):
        radii = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
        typical = float(np.median(radii))
        if typical <= 0:
            raise ValueError("Degenerate camera centres in unit alignment")
        keep &= radii <= 100 * typical
    if keep.sum() < max(3, len(x) / 2):
        raise ValueError("No majority of camera centres for unit alignment")
    a, b = x[keep], y[keep]
    xc, yc = a - a.mean(0), b - b.mean(0)
    u, singular, vt = np.linalg.svd(np.einsum("ni,nj->ij", yc, xc))
    signs = np.array([1., 1., np.linalg.det(u @ vt)])
    rotation = u @ np.diag(signs) @ vt
    scale = float((singular * signs).sum() / np.square(xc).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Invalid global scale alignment")
    translation = b.mean(0) - scale * (rotation @ a.mean(0))
    return scale, rotation, translation, keep


def export_component(run, config, scene, native, initial_model, support):
    from scripts.stages.export_vidmap_cameras import export
    metadata = json.loads((run / "run.json").read_text())
    camera_only = metadata.get("camera_export_only", False)
    pairs = [(im, initial_model.find_image_with_name(im.name)) for im in native.images.values() if im.has_pose]
    pairs = [(a, b) for a, b in pairs if b is not None and b.has_pose]
    if len(pairs) < 3 and not camera_only:
        raise RuntimeError("Too few shared cameras to retain the initializer's arbitrary meshing units")
    # One similarity changes only coordinates/units, never relative geometry.
    x = np.asarray([a.projection_center() for a, b in pairs]).reshape(-1, 3)
    y = np.asarray([b.projection_center() for a, b in pairs]).reshape(-1, 3)
    if len(pairs) >= 3:
        scale, rotation, translation, fit_mask = dense_unit_similarity(x, y)
        unit_audit = {"estimator": "initializer camera-centre least-squares similarity"}
    else:
        scale, rotation, translation, fit_mask = 1., np.eye(3), np.zeros(3), np.ones(len(pairs), dtype=bool)
        unit_audit = {"estimator": "native arbitrary units; insufficient shared cameras for a similarity",
                      "density_comparable_to_reference": False}
    reference_root = Path(metadata.get("parent_run", run))
    if (reference_root / "meshing_reference.json").is_file():
        from house2mesh.keystone_units import step_scale
        reference = json.loads((reference_root / "meshing_reference.json").read_text())
        centres = {im.name: im.projection_center() for im in native.images.values() if im.has_pose}
        try:
            scale, unit_audit = step_scale(centres, reference)
        except ValueError as exc:
            if "parent_run" not in metadata or "Fewer than three" not in str(exc):
                raise
            unit_audit.update(fallback_reason=str(exc), density_comparable_to_reference=False)
        if len(pairs) >= 3:
            translation = y[fit_mask].mean(0) - scale * (rotation @ x[fit_mask].mean(0))
    similarity = pycolmap.Sim3d(scale, pycolmap.Rotation3d(rotation), translation)
    aligned = deepcopy(native)
    aligned.transform(similarity)
    for image in native.images.values():
        if not image.has_pose:
            continue
        for point in [p for p in image.points2D if p.has_point3D()][:3]:
            before = image.cam_from_world() * native.points3D[point.point3D_id].xyz
            after = aligned.images[image.image_id].cam_from_world() * aligned.points3D[point.point3D_id].xyz
            np.testing.assert_allclose(after, before * scale, atol=1e-8, rtol=1e-6)
    residuals = np.linalg.norm(scale * np.einsum("ij,nj->ni", rotation, x) + translation - y, axis=1)
    if not np.isfinite(residuals).all():
        raise RuntimeError("Nonfinite camera residuals in dense unit alignment")
    alignment = {"type": "one global positive similarity; native output retained unchanged",
                 "purpose": "explicit arbitrary meshing units; no local pose or shape correction",
                 "units": unit_audit,
                 "scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
                 "shared_cameras": len(pairs), "camera_residual_median": float(np.median(residuals)) if len(pairs) else None,
                 "camera_residual_p95": float(np.percentile(residuals, 95)) if len(pairs) else None, "camera_space_scaling_checked": True,
                 "fit_rule": "exclude centres beyond 100 times median radius in either cloud, fit only",
                 "fit_cameras": int(fit_mask.sum()) if len(pairs) >= 3 else 0,
                 "fit_only_excluded": [{"name": pairs[i][0].name, "retained_3d_observations": pairs[i][0].num_points3D,
                                        "aligned_residual": float(residuals[i])} for i in np.flatnonzero(~fit_mask)],
                 "all_native_geometry_retained": True}
    if not fit_mask.all():
        LOG.warning("Excluded %d extreme camera centres from the UNIT FIT ONLY; native poses/points are retained: %s",
                    (~fit_mask).sum(), alignment["fit_only_excluded"])
    write_json(run / "dense_alignment.json", alignment)
    dense_model = config.output / "dense-sparse"
    dense_model.mkdir(exist_ok=True)
    aligned.write_binary(dense_model)
    export(run, dense_model, "Keystone in recorded arbitrary meshing", list(scene.image_names),
           minimum_cameras=1 if camera_only else 3)
    coverage = json.loads((run / "coverage.json").read_text())
    initial = json.loads((run / "initialization_check.json").read_text())
    missing = set(initial["missing_initial_names"])
    rows = json.loads((run / "optimized_cameras.json").read_text())["cameras"]
    coverage.update(initial_registered=initial["initial_registered"],
                    selection="all eligible images; no new keyframe rejection",
                    newly_registered_names=[r["name"] for r in rows if r["name"] in missing],
                    native_registered_cameras=support["native_registered_cameras"],
                    unsupported_native_poses=len(support["excluded_cameras"]),
                    unplaced_originals=sorted(set([row["original"] for row in support["excluded_cameras"]]
                                                 + support.get('unregistered_originals', []))),
                    supported_cameras_total=support["supported_cameras"],
                    other_component_cameras=support["supported_cameras"] - len(rows),
                    dense_export_rule=support["export_rule"])
    coverage["matched_inputs"] = coverage.pop("automatic_keyframes")
    write_json(run / "coverage.json", coverage)
    report = json.loads((run / "run.json").read_text())
    report.pop("automatic_keyframes", None)
    report["coverage"] = {k: v for k, v in coverage.items() if not isinstance(v, list)}
    report["coverage"]["newly_registered"] = len(coverage["newly_registered_names"])
    write_json(run / "run.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--stage", choices=["initial", "retrieval", "matching", "refinement", "cameras"], required=True)
    args = cli.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(6)
    run = args.run.resolve()
    config = Config(dataset="house", root=run / "inputs", output=run / "keystone",
                    camera_model="PINHOLE", shared_camera=True, chunk_layout="sequence")
    config.output.mkdir(exist_ok=True)
    scene = read_scene("scene", config.root)
    if args.stage == "initial":
        initial_cameras(run, config, scene)
    elif args.stage == "retrieval":
        retrieval_pairs(config, scene)
    elif args.stage == "matching":
        from house2mesh.keystone_loma import selected_loma
        variant = json.loads((run / "run.json").read_text())["config"]["matcher"]
        with selected_loma(variant):
            matching(run, config, scene)
    elif args.stage == "refinement":
        refinement(run, config)
    else:
        export_cameras(run, config, scene)


if __name__ == "__main__":
    main()
