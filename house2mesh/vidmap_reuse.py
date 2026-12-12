"""Reuse finalized raw correspondences, regenerating every prior-dependent stage.

VidMap deletes its temporary tracking cache after a local run. The finalized
database still contains the original keypoints and raw matches (separately from
two-view inliers). Recover those observations without reusing solved geometry.
"""
from __future__ import annotations

from argparse import Namespace
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess

import h5py
import numpy as np
import yaml

from house2mesh.inputs import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
OBSERVATION_TABLES = ("images", "keypoints", "matches", "frames", "frame_data", "rigs", "rig_sensors")


def readonly_database(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def observation_hashes(path):
    """Hash ordered raw observations and associations, excluding estimated geometry."""
    result = {}
    with readonly_database(path) as db:
        for table in OBSERVATION_TABLES:
            columns = len(db.execute(f"PRAGMA table_info({table})").fetchall())
            order = ",".join(str(i + 1) for i in range(columns))
            digest = hashlib.sha256()
            count = 0
            for row in db.execute(f"SELECT * FROM {table} ORDER BY {order}"):
                for value in row:
                    payload = value if isinstance(value, bytes) else json.dumps(value).encode()
                    digest.update(len(payload).to_bytes(8, "little"))
                    digest.update(payload)
                count += 1
            result[table] = {"rows": count, "sha256": digest.hexdigest()}
    return result


def require_prior_only_change(previous, current):
    previous = json.loads(json.dumps(previous))
    previous["depth"]["backend"]["window_size"] = current["depth"]["backend"]["window_size"]
    for key in ("name", "camera_priors"):
        if key in current:
            previous[key] = current[key]
    if previous != current:
        raise ValueError("Match reuse permits only native depth-window and camera-prior changes")


def require_calibration_only_mapping_change(previous, current):
    allowed = json.loads(json.dumps(previous))
    allowed["name"] = current["name"]
    for group, key in (("calibration", "vgc_focal_prior"),):
        allowed["mapper"][group][key] = current["mapper"][group][key]
    allowed["mapper"]["vgc"]["filter"]["enabled"] = current["mapper"]["vgc"]["filter"]["enabled"]
    allowed["mapper"]["ba"]["focal_prior"]["weight_multiplier"] = current["mapper"]["ba"]["focal_prior"]["weight_multiplier"]
    if allowed != current:
        raise ValueError("Reuse requires unchanged mapping settings outside the native calibration preset")


def require_mapping_reuse_change(previous, current, *, calibration=False, depth_scale_filtering="unpatched"):
    allowed = json.loads(json.dumps(previous))
    if depth_scale_filtering == "pr70":
        # The complete PR adds one option. Existing thresholds and all other
        # mapping settings must still match; this does not authorize tuning it.
        if current["mapper"]["ba"]["depth"].get("gross_outlier_threshold") != 2.0:
            raise ValueError("PR #70 reuse requires its native gross-outlier threshold 2.0")
        allowed["mapper"]["ba"]["depth"]["gross_outlier_threshold"] = 2.0
    elif depth_scale_filtering != "unpatched":
        raise ValueError("Unknown depth-scale filtering variant")
    for stage in ("gp", "ba"):
        allowed["mapper"][stage]["temporal"]["enabled"] = current["mapper"][stage]["temporal"]["enabled"]
    if calibration:
        require_calibration_only_mapping_change(allowed, current)
    elif allowed != current:
        raise ValueError("Complete frontend reuse permits only the temporal smoothing switches to change")


def validate_match_provenance(mask, retained_count, min_inliers):
    """COLMAP clears raw lists shorter than the unchanged verification minimum."""
    original_count = mask["matchCount"]
    if any(i < 0 or i >= original_count for i in mask["loopClosureMatchIndices"]):
        raise ValueError("Invalid loop-closure match indices")
    pruned = retained_count == 0 and 0 < original_count < min_inliers
    if original_count != retained_count and not pruned:
        raise ValueError("Loop-closure provenance disagrees with raw matches")
    return pruned


def context(run):
    """Validate a completed source and recover its exact automatic selection."""
    from vidmap.configuration.build import build_frontend_config_from_args, build_mapping_config_from_args
    from vidmap.configuration.dump import config_to_dict
    from vidmap.datasets.prepare.helpers.rig_capture import load_capture
    from vidmap.frontend.cache import (cache_metadata, certify_complete_artifact,
        mark_incremental_cache_complete, prepare_incremental_cache, write_single_dataset)
    from vidmap.frontend.identity import FrontendIdentity, semantic_frontend_fingerprint
    from vidmap.frontend.image_dataset import FrameSequence
    from vidmap.frontend.keyframes.processing import KeyframePlan
    from vidmap.frontend.paths import build_frontend_paths
    from vidmap.mapper.inputs import MapperInputs

    report = json.loads((run / "run.json").read_text())
    source = Path(report["reused_from"])
    old = json.loads((source / "run.json").read_text())
    if not (report.get("reuse_matches") or report.get("reuse_frontend")) or old["status"] != "completed":
        raise ValueError("Reuse requires an explicitly recorded, completed source")
    for key in ("input_sequence_sha256", "input_content_sha256", "sources"):
        if report[key] != old[key]:
            raise ValueError(f"Reused source differs: {key}")
    for name, entry in old["sources"].items():
        if isinstance(entry, dict) and "revision" in entry:
            actual = subprocess.check_output(["git", "-C", str(ROOT / "vendor" / name),
                                              "rev-parse", "HEAD"], text=True).strip()
            if actual != entry["revision"]:
                raise ValueError(f"Native source revision changed: {name}")

    old_conf = yaml.safe_load((source / "vidmap/frontend_config.yaml").read_text())
    settings = report["config"]
    conf = build_frontend_config_from_args(Namespace(frontend_conf=settings["frontend"]), (
        f"matcher.name={settings['matcher']}", "matcher.compile=false", "depth.backend.compile=false",
        f"depth.backend.window_size={settings['native_depth_window']}"))
    require_prior_only_change(old_conf, config_to_dict(conf))
    if report.get("reuse_frontend") and old_conf != config_to_dict(conf):
        raise ValueError("Complete frontend reuse requires identical frontend settings")
    if (conf.pipeline.rig is not None or conf.pipeline.camera_priors.estimator not in ("da3", "geocalib")
            or conf.pipeline.camera_priors.camera_model != "PINHOLE"
            or conf.pipeline.camera_priors.initialization != "predicted"):
        raise ValueError("This reuse path supports estimated pinhole monocular calibration")
    if report.get("reuse_depth") and old_conf["depth"] != config_to_dict(conf)["depth"]:
        raise ValueError("Depth reuse requires identical depth settings")
    from .vidmap import mapping_overrides
    mapping = build_mapping_config_from_args(Namespace(mapping_conf=settings["mapping"]),
        mapping_overrides(settings.get("temporal_smoothing", "on")))
    require_mapping_reuse_change(
        yaml.safe_load((source / "vidmap/mapping_config.yaml").read_text()), config_to_dict(mapping),
        calibration=not report.get("reuse_frontend", False),
        depth_scale_filtering=settings.get("depth_scale_filtering", "unpatched"))

    work = run / "vidmap/prior_rebuild"
    work.mkdir(parents=True, exist_ok=True)
    boundary = source / "vidmap/mapper_inputs"
    manifest_path = boundary / "manifest.json"
    if sha256(manifest_path) != report["reused_frontend_manifest_sha256"]:
        raise ValueError("Source manifest changed after preparation")
    manifest = json.loads(manifest_path.read_text())
    # Copy finalized payloads only. Read-only SQLite clients may leave empty WAL
    # sidecars beside the source; never open that source through PyCOLMAP.
    for suffix in ("-wal", "-journal"):
        sidecar = boundary / ("database_complete.db" + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Source database has uncheckpointed writes")
    verified = work / "source_boundary"
    verified.mkdir(exist_ok=True)
    for name, proof in manifest["artifacts"].items():
        if Path(name).name != name:
            raise ValueError("Invalid source artifact name")
        path = boundary / name
        if path.stat().st_size != proof["size"] or sha256(path) != proof["sha256"]:
            raise ValueError(f"Source artifact checksum mismatch: {name}")
        shutil.copyfile(path, verified / name)
    shutil.copyfile(manifest_path, verified / "manifest.json")
    MapperInputs.from_directory(verified).validate()

    capture = load_capture(run / "inputs")
    snapshot = capture.snapshot()
    if snapshot.fingerprint() != manifest["frontend_identity"]["source_fingerprint"]:
        raise ValueError("Working images or capture associations changed")
    identity = FrontendIdentity.from_config(conf, dataset="local", scene="local", mode="all",
        testset_id="input", reference_image_ids=tuple(capture.rec.images),
        source_fingerprint=snapshot.fingerprint())
    # The old boundary must represent precisely the old window configuration.
    old_native = build_frontend_config_from_args(Namespace(frontend_conf=old["config"]["frontend"]), (
        f"matcher.name={settings['matcher']}", "matcher.compile=false", "depth.backend.compile=false",
        f"depth.backend.window_size={old_conf['depth']['backend']['window_size']}"))
    if semantic_frontend_fingerprint(old_native) != manifest["frontend_identity"]["config_fingerprint"]:
        raise ValueError("Source boundary is not certified for its recorded configuration")

    database = verified / "database_complete.db"
    raw_hashes = observation_hashes(database)
    with readonly_database(database) as db:
        images = []
        for image_id, name in db.execute("SELECT image_id,name FROM images ORDER BY name"):
            image = capture.image(name)
            if image.image_id != image_id:
                raise ValueError("Reused image IDs differ from the input capture")
            images.append((image_id, name, image.frame_id))
        keypoints = {}
        for image_id, name, _ in images:
            rows, cols, payload = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (image_id,)).fetchone()
            if cols != 2:
                raise ValueError("Expected native two-column keypoints")
            xy = np.frombuffer(payload, np.float32).reshape(rows, cols)
            if not np.isfinite(xy).all():
                raise ValueError("Nonfinite reused keypoints")
            keypoints[name] = xy - np.float32(.5)
            np.testing.assert_array_equal(keypoints[name] + np.float32(.5), xy)
        counts = {iid: len(keypoints[name]) for iid, name, _ in images}
        names_by_id = {iid: name for iid, name, _ in images}
        pairs, match_counts = [], {}
        for pid, rows, cols, payload in db.execute("SELECT pair_id,rows,cols,data FROM matches ORDER BY pair_id"):
            first, second = divmod(pid, 2147483647)
            matches = np.frombuffer(payload or b"", np.uint32).reshape(rows, cols)
            if cols != 2 or (rows and ((matches[:, 0] >= counts[first]).any() or (matches[:, 1] >= counts[second]).any())):
                raise ValueError("Invalid raw match indices")
            pair = (names_by_id[first], names_by_id[second])
            pairs.append(pair)
            match_counts[frozenset(pair)] = rows
    masks = json.loads((verified / "lc_masks.json").read_text())["pairs"]
    pruned = []
    for mask in masks:
        count = match_counts[frozenset((mask["first"], mask["second"]))]
        if validate_match_provenance(mask, count, conf.pipeline.preparation.geom_verif.min_num_inliers):
            pruned.append(mask["matchCount"])
    if len(masks) != len(pairs):
        raise ValueError("Loop-closure pair inventory differs")

    names = tuple(name for _, name, _ in images)
    frame_ids = tuple(fid for _, _, fid in images)
    if list(frame_ids) != manifest["frame_sequence"]["frame_ids"]:
        raise ValueError("Selected timeline differs from source manifest")
    paths = build_frontend_paths(work, "reused", conf.pipeline.depth.depth_model,
                                use_geocalib=conf.pipeline.camera_priors.estimator == "geocalib")
    upstream = {"source_manifest": sha256(manifest_path), "database": sha256(database)}
    selection_metadata = cache_metadata(stage="reused_keyframe_selection", config=conf.pipeline.keyframes,
        ordered_inputs={"names": names, "frame_ids": frame_ids}, upstream=upstream,
        payload_format="source-database-selected-frame-ids")
    write_single_dataset(paths.admitted_frames_path, np.asarray(frame_ids), selection_metadata)
    plan = KeyframePlan(frame_ids, FrameSequence.from_scene(capture),
        certify_complete_artifact(paths.admitted_frames_path, selection_metadata))
    features_metadata = cache_metadata(stage="sparse_features", config={"recovery": "colmap-minus-half-pixel-v1"},
        ordered_inputs={"images": names}, upstream=upstream, payload_format="recovered-native-keypoints")
    prepare_incremental_cache(paths.sparse_features_path, features_metadata, overwrite=True)
    with h5py.File(paths.sparse_features_path, "a") as f:
        for name, xy in keypoints.items():
            f.create_group(name).create_dataset("keypoints", data=xy)
    mark_incremental_cache_complete(paths.sparse_features_path, features_metadata, names)
    audit = {"source": str(source), "source_manifest_sha256": sha256(manifest_path),
        "working_input_fingerprint": snapshot.fingerprint(), "automatic_keyframes": len(names),
        "raw_pairs": len(pairs), "raw_matches": sum(match_counts.values()),
        "previously_cleared_below_minimum_pairs": len(pruned),
        "previously_cleared_correspondences": sum(pruned),
        "reuse_limit": "COLMAP previously cleared 1–14-match pairs; they cannot satisfy the unchanged 15-inlier minimum",
        "source_observation_hashes": raw_hashes, "keypoint_roundtrip_exact": True,
        "loop_provenance_valid": True, "prior_settings": {
            "depth.backend.window_size": [old_conf["depth"]["backend"]["window_size"], settings["native_depth_window"]],
            "calibration_preset": [old["config"]["frontend"], settings["frontend"]]},
        "matching_origin": report.get("matching_origin"),
        "regenerated": ["depth", "DA3 calibration priors", "geometric verification", "complete mapping"]}
    write_json(run / "match_reuse_check.json", audit)
    return conf, capture, snapshot, identity, paths, plan, verified, pairs, audit


def reuse_depth(run, verified, paths, plan, options, snapshot):
    """Keep certified priors byte-identical; calibration never conditions pinhole DA3."""
    from vidmap.frontend.cache import cache_metadata, certify_incremental_artifact, read_cache_metadata
    from vidmap.frontend.depth import (DepthFrontendResult, _depth_options_cache_config,
                                      _depth_ordered_inputs, da3_cache_identity)
    source = Path(json.loads((run / "run.json").read_text())["reused_from"])
    inputs = _depth_ordered_inputs(plan.names, snapshot.image_content_fingerprint(plan.names), plan.streams)
    config = {"options": _depth_options_cache_config(options), "backend": da3_cache_identity(options.backend)}
    contracts, proofs = {}, {}
    for kind, origin, target in (
        ("sampled", verified / "depth_maps.h5", paths.depth_maps_path),
        ("full", source / "vidmap/full_depth_maps.h5", paths.full_depth_maps_path),
    ):
        metadata = read_cache_metadata(origin)
        expected = cache_metadata(stage="depth" if kind == "sampled" else "full_depth",
            config=config if kind == "sampled" else {**config, "native_resolution": True},
            ordered_inputs=inputs,
            upstream=metadata["upstream_fingerprints"] if kind == "sampled" else {},
            payload_format=metadata["payload_format"] if kind == "sampled" else "per-image-full-depth-v2")
        # Sampled upstream identity belongs to the source features. Their exact
        # coordinates/order were verified above, rather than relabeling the cache.
        contracts[kind] = certify_incremental_artifact(origin, expected, plan.names)
        shutil.copyfile(origin, target)
        source_hash = sha256(origin)
        if sha256(target) != source_hash:
            raise ValueError("Depth changed while copying the certified source")
        proofs[kind] = {"source": str(origin), "sha256": source_hash,
                       "artifact_fingerprint": contracts[kind].fingerprint}
    write_json(run / "depth_reuse_check.json", {
        "raw_priors_bitwise_identical": True, "frames": len(plan.names), "artifacts": proofs,
        "depth_settings_and_ordered_inputs_validated": True,
        "geometry": "Pinhole raw axial-z priors; all poses and depth scales will be reoptimized",
        "source_feature_coordinates_and_order_validated": True})
    return DepthFrontendResult(sampled=contracts["sampled"], full=contracts["full"])


def rebuild(run, device):
    import pycolmap
    from vidmap.datasets.capture import copy_unposed_reconstruction
    from vidmap.frontend.colmap_database import run_geometric_verification
    from vidmap.frontend.depth import DepthEstimator
    from vidmap.frontend.depth_output import publish_full_depth_output
    from vidmap.frontend.preparation.camera_priors import CalibrationResult, apply_calibration
    from vidmap.frontend.preparation.geometric_verification import _finalize_sqlite_generation, _verification_options
    from vidmap.frontend.preparation.mapper_inputs import write_mapper_inputs
    from vidmap.reconstruction import write_local_input_provenance
    from vidmap.utils.device import resolve_device

    conf, capture, snapshot, identity, paths, plan, verified, pairs, audit = context(run)
    print(f"Validated {len(plan.names)} selected views and {len(pairs)} raw matching pairs", flush=True)
    report = json.loads((run / "run.json").read_text())
    if report.get("reuse_frontend"):
        if not report.get("reuse_depth"):
            raise ValueError("Complete certified frontend reuse requires explicit depth reuse")
        from vidmap.mapper.inputs import MapperInputs
        depth = reuse_depth(run, verified, paths, plan, conf.pipeline.depth, snapshot)
        output = run / "vidmap"
        target = output / "mapper_inputs"
        target.mkdir(exist_ok=True)
        manifest = json.loads((verified / "manifest.json").read_text())
        for name in (*manifest["artifacts"], "manifest.json"):
            shutil.copyfile(verified / name, target / name)
            if sha256(target / name) != sha256(verified / name):
                raise ValueError(f"Frontend artifact changed while copying: {name}")
        MapperInputs.from_directory(target).validate()
        publish_full_depth_output(output, paths.full_depth_maps_path, depth.full)
        write_local_input_provenance(target, capture.rgb_dir, overwrite=True)
        shutil.copyfile(Path(report["reused_from"]) / "vidmap/frontend_config.yaml", output / "frontend_config.yaml")
        audit.update(raw_observations_unchanged=True, regenerated_observation_hashes=audit["source_observation_hashes"],
                     complete_frontend_bitwise_identical=True, geometric_verification_reused=True,
                     new_manifest_sha256=sha256(target / "manifest.json"), regenerated=["complete mapping"],
                     copied_artifacts={name: sha256(target / name) for name in manifest["artifacts"]})
        write_json(run / "match_reuse_check.json", audit)
        print("Reused the certified frontend and depth byte-for-byte; all poses and scales will be reoptimized", flush=True)
        return
    if report.get("reuse_depth"):
        depth = reuse_depth(run, verified, paths, plan, conf.pipeline.depth, snapshot)
        print(f"Reused {len(plan.names)} certified sampled/full depth priors without inference", flush=True)
    else:
        depth = DepthEstimator(scene_parser=capture, paths=paths, force_recompute=False, keyframes=plan,
            options=conf.pipeline.depth, image_content_fingerprint=snapshot.image_content_fingerprint(plan.names),
            calibration_enabled=conf.pipeline.camera_priors.estimator == "da3",
            device=resolve_device(device)).estimate(cache_full_depth_maps=True)
    initial = copy_unposed_reconstruction(capture.rec, plan.names)
    if conf.pipeline.camera_priors.estimator == "geocalib":
        from vidmap.frontend.geocalib import CameraPriorEstimator
        artifact = CameraPriorEstimator(rgb_dir=capture.rgb_dir, per_image_path=paths.geocalib_per_image_path,
            batch_path=paths.geocalib_batch_path, force_recompute=False, keyframe_names=plan.names,
            options=conf.pipeline.camera_priors, image_content_fingerprint=snapshot.image_content_fingerprint(plan.names),
            device=resolve_device(device)).estimate()
        calibration_path = (paths.geocalib_batch_path if conf.pipeline.camera_priors.inference == "selected_batch"
                            else paths.geocalib_per_image_path)
    else:
        artifact, calibration_path = depth.sampled, paths.depth_maps_path
    calibration = CalibrationResult.from_artifact(path=calibration_path, reconstruction=initial,
        image_names=plan.names, options=conf.pipeline.camera_priors, artifact=artifact)
    apply_calibration(calibration, initial)
    database = paths.sparse_features_path.parent / "database_regenerated.db"
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(database) + suffix).unlink(missing_ok=True)
    shutil.copyfile(verified / "database_complete.db", database)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM two_view_geometries")
    with pycolmap.Database.open(database) as db:
        with pycolmap.DatabaseTransaction(db):
            for camera in initial.cameras.values():
                camera.has_prior_focal_length = False
                db.update_camera(camera)
    options = conf.pipeline.preparation.geom_verif
    run_geometric_verification(database, pairs, True, _verification_options(options, options.max_H_inlier_ratio))
    _finalize_sqlite_generation(database)
    after = observation_hashes(database)
    if after != audit["source_observation_hashes"]:
        raise ValueError("Raw observations changed while regenerating verification")
    old_manifest = json.loads((verified / "manifest.json").read_text())
    output = run / "vidmap"
    sources = {
        "database_complete.db": database, "depth_maps.h5": paths.depth_maps_path,
        "lc_masks.json": verified / "lc_masks.json"}
    if calibration.evidence.estimator == "geocalib":
        from vidmap.mapper.inputs.snapshot import calibration_artifact_name
        sources[calibration_artifact_name(calibration.evidence.estimator, calibration.evidence.inference)] = calibration.path
    result = write_mapper_inputs(output / "mapper_inputs", sources, None,
        frontend_identity=identity.as_dict(), frame_sequence=old_manifest["frame_sequence"],
        calibration=calibration.evidence)
    publish_full_depth_output(output, paths.full_depth_maps_path, depth.full)
    write_local_input_provenance(result.directory, capture.rgb_dir, overwrite=True)
    audit.update(raw_observations_unchanged=True, regenerated_observation_hashes=after,
                 new_manifest_sha256=sha256(result.directory / "manifest.json"),
                 regenerated=(["depth"] if not report.get("reuse_depth") else []) +
                    [f"{calibration.evidence.estimator} calibration priors", "geometric verification", "complete mapping"],
                 initial_camera_params={str(cid): cam.params.tolist() for cid, cam in initial.cameras.items()})
    write_json(run / "match_reuse_check.json", audit)
    print("Regenerated native priors and geometric verification; raw observations are unchanged", flush=True)
