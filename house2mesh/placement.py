"""Camera registration with sequence proposals and geometric verification."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pycolmap as pc

from .inputs import json_digest, require_managed_tree, sha256, write_json


def seed_images(database, stage, names):
    """Assign content-ordered camera, frame and image IDs before parallel extraction."""
    if database.is_file():
        return
    sizes = {r['image']:r['size'] for r in json.loads((stage/'index.json').read_bytes())['receipts']}
    folders = sorted({Path(n).parent for n in names})
    cameras = {folder:i for i, folder in enumerate(folders, 1)}
    rec = pc.Reconstruction()
    for i,name in enumerate(sorted(names), 1):
        camera_id = cameras[Path(name).parent]
        width,height = sizes[name]
        if camera_id not in rec.cameras:
            camera = pc.Camera.create_from_model_name(camera_id,'SIMPLE_RADIAL',.93*max(width,height),width,height)
            rec.add_camera_with_trivial_rig(camera)
        elif [rec.camera(camera_id).width,rec.camera(camera_id).height] != [width,height]:
            raise ValueError('Images grouped under one lens have different raster dimensions')
        rec.add_image_with_trivial_frame(pc.Image(name=name,image_id=i,camera_id=camera_id))
    with tempfile.TemporaryDirectory(dir=database.parent,prefix='.camera-seed-') as directory:
        staged = Path(directory)/'features.db'
        with pc.Database.open(staged) as db:
            for i in sorted(rec.cameras):
                db.write_camera(rec.camera(i),use_camera_id=True)
                db.write_rig(rec.rig(i),use_rig_id=True)
            for i in sorted(rec.images):
                db.write_frame(rec.frame(i),use_frame_id=True)
                db.write_image(rec.image(i),use_image_id=True)
        os.replace(staged,database)


def extract(database, stage, names, threads):
    seed_images(database,stage,names)
    reader = pc.ImageReaderOptions(camera_model="SIMPLE_RADIAL",
                                   default_focal_length_factor=0.93)
    options = pc.FeatureExtractionOptions(use_gpu=False, num_threads=threads, max_image_size=1280)
    options.sift.max_num_features = 4200
    pc.extract_features(database, stage / "images", image_names=names, camera_mode=pc.CameraMode.PER_FOLDER,
                        reader_options=reader, extraction_options=options, device=pc.Device.cpu)


def retrieval_descriptors(database, selected_names=None):
    """An input-local visual vocabulary. Burst-suppressed word counts retrieve rolled views."""
    with pc.Database.open(database) as db:
        images = sorted((x for x in db.read_all_images()
                         if selected_names is None or x.name in selected_names), key=lambda x: x.name)
        descriptors = [np.asarray(db.read_descriptors(x.image_id).data).copy() for x in images]
    generator = np.random.default_rng(42)
    blocks = [x[generator.choice(len(x), size=min(len(x), 64), replace=False)] for x in descriptors if len(x)]
    if not blocks:
        if selected_names is not None:
            return [x.name for x in images], np.empty((len(images), 0), dtype=np.float32)
        raise ValueError("No features were detected in the images.")
    examples = np.concatenate(blocks)
    vocab = examples[generator.choice(len(examples), size=min(4096, len(examples)), replace=False)]
    cv2.setRNGSeed(42)
    tree = cv2.flann_Index(np.ascontiguousarray(vocab, dtype=np.float32), dict(algorithm=1, trees=4))
    hist = np.zeros((len(images), len(vocab)), dtype=np.float32)
    for i, descriptors_i in enumerate(descriptors):
        if len(descriptors_i):
            words, _ = tree.knnSearch(np.float32(descriptors_i), 1, params={"checks": 48})
            hist[i] = np.bincount(words.ravel(), minlength=len(vocab))
    idf = np.log((len(images)+1) / (1 + (hist > 0).sum(axis=0))) + 0.15
    hist = np.float32(np.sqrt(hist) * idf)
    hist /= np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-7)
    return [x.name for x in images], hist


def distant_pairs(database, sequence, neighbors=10):
    """Retrieve distant views using their features and sequence distance."""
    order = {name: i for i, name in enumerate(sequence)}
    names, words = retrieval_descriptors(database, order.keys())
    positions = np.array([order[name] for name in names])
    usable = np.any(words != 0, axis=1)
    pairs = set()
    for i in np.flatnonzero(usable):
        other = np.flatnonzero(usable & (np.abs(positions - positions[i]) > neighbors))
        if len(other):
            scores = words[other] @ words[i]
            # The vocabulary returns content names in sorted order, including for tied scores.
            for j in other[np.argsort(-scores, kind="stable")[:12]]:
                pairs.add(tuple(sorted((names[i], names[j]))))
    return pairs


def candidate_pairs(database, stage, sequence, loop_closures=False, neighbors=10):
    if sequence is None:
        raise ValueError("An ordered sequence is required.")
    pairs = {tuple(sorted((name, other))) for i, name in enumerate(sequence)
             for other in sequence[i + 1:i + 1 + neighbors] if name != other}
    if loop_closures and len(sequence) > neighbors + 1:
        pairs.update(distant_pairs(database, sequence, neighbors))
    return sorted(pairs)


def match(database, pairs_file, threads):
    options = pc.FeatureMatchingOptions(use_gpu=False, num_threads=threads)
    pairs = pc.ImportedPairingOptions(match_list_path=str(pairs_file), block_size=160)
    verify = pc.TwoViewGeometryOptions()
    verify.ransac.random_seed = 42
    verify.ransac.max_error = 3.0
    pc.match_image_pairs(database, matching_options=options, pairing_options=pairs,
                         verification_options=verify, device=pc.Device.cpu)


def map_components(database, stage, out, threads, names):
    # Image registration has several native random generators. Parallel
    # initialization can choose a different seed pair in repetitive interiors.
    # Feature extraction and dense stereo still use the requested worker count.
    pc.set_random_seed(42)
    options = pc.IncrementalPipelineOptions(num_threads=1, random_seed=42)
    options.mapper.num_threads = 1
    options.mapper.random_seed = 42
    options.triangulation.random_seed = 42
    options.image_names = names
    options.min_model_size = min(8, len(names))
    options.ba_global_frames_ratio = 1.3
    options.ba_global_points_ratio = 1.3
    options.ba_global_max_refinements = 2
    options.mapper.init_min_tri_angle = 6.0
    options.mapper.init_min_num_inliers = 55
    options.min_focal_length_ratio = 0.35
    options.max_focal_length_ratio = 2.6
    out.mkdir(parents=True, exist_ok=True)
    return pc.incremental_mapping(database, stage / "images", out, options=options)


def solve(stage: Path, cache: Path, names=None, sequence=None, threads=6, loop_closures=False, neighbors=10):
    prep = json.loads((stage / "index.json").read_bytes())
    prepared = [r["image"] for r in prep["receipts"]]
    available = set(prepared)
    selected = available if names is None else set(names)
    if not selected <= available or len(selected) < 3:
        raise ValueError("Camera input must have three or more prepared images.")
    if sequence is None and prep.get("sequence_sha256") is not None:
        sequence = prepared
    if sequence is not None:
        sequence = [name for name in sequence if name in selected]
        if len(sequence) != len(selected) or set(sequence) != selected:
            raise ValueError("Camera sequence must contain each selected image once.")
    names = sorted(selected) if sequence is None else sequence
    key = json_digest({"prepare": prep["key"], "source": sha256(Path(__file__)), "images": names,
                       "input_sequence_sha256": prep.get("sequence_sha256"),
                       "sequence": sequence, "loop_closures": loop_closures, "neighbors": neighbors, "pycolmap": pc.__version__})
    work = cache.resolve() / ("placement-" + key)
    require_managed_tree(work)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "features.db"
    pair_file = work / "pairs.txt"
    with (work / "stage.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (work / "index.json").is_file():
            meta = json.loads((work/"index.json").read_bytes())
            for asset, digest in meta["model_file_hashes"].items():
                if not (work/asset).is_file() or sha256(work/asset) != digest:
                    raise ValueError(f"Camera cache is incomplete or modified: {work/asset}")
            return work
        print(f"Estimating camera geometry for {len(names)} images in {work}", flush=True)
        extract(db, stage, names, threads)
        if not pair_file.is_file():
            pairs = candidate_pairs(db, stage, sequence, loop_closures, neighbors)
            part = pair_file.with_suffix(".part")
            part.write_text("".join(f"{a} {b}\n" for a, b in pairs))
            os.replace(part, pair_file)
        match(db, pair_file, threads)
        out = work / "sparse"
        models = map_components(db, stage, out, threads, names)
        summary = []
        seen = set()
        expected = Counter(tuple(sorted(r.image(i).name for i in r.reg_image_ids())) for r in models.values())
        archived = Counter()
        for folder in sorted((p for p in out.iterdir() if p.name.isdigit()),key=lambda p:int(p.name)):
            identifier = int(folder.name)
            rec = pc.Reconstruction(folder)
            registered = sorted(rec.image(i).name for i in rec.reg_image_ids())
            archived[tuple(registered)] += 1
            seen.update(registered)
            summary.append({"id": identifier, "path": f"sparse/{identifier}", "registered": registered,
                            "point_count": rec.num_points3D(), "track_length_mean": rec.compute_mean_track_length(),
                            "fitted_error_px": rec.compute_mean_reprojection_error()})
        if archived != expected:
            raise RuntimeError('Saved camera membership differs from the returned mapper models')
        write_json(work/"index.json", {"key": key, "models": summary, "sequence": sequence,
                   "loop_closures": loop_closures,
                   "input_sequence_sha256": prep.get("sequence_sha256"),
                   "unregistered": sorted(set(names) - seen), "component_placement": "independent_local_frames",
                   "model_file_hashes": {p.relative_to(work).as_posix(): sha256(p)
                                         for p in sorted(out.rglob("*.bin"))}})
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--names", type=Path, help="Subset of prepared content-relative paths, one per line")
    args = parser.parse_args()
    names = args.names.read_text().splitlines() if args.names else None
    print(solve(args.stage, args.cache, names=names, threads=args.threads), flush=True)
