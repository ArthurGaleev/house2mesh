"""Compare saved pinhole reconstructions on shared evidence, without optimization.

These are in-sample consistency diagnostics, not ground-truth layout scores.
Run with the existing VidMap environment sourced via scripts/env_vidmap.sh.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pycolmap

from house2mesh.inputs import sha256, write_json
from house2mesh.vidmap_reuse import observation_hashes, readonly_database

# Points very close to a camera amplify floating-point cancellation in the
# equivalent matrix and PyCOLMAP projections. A millionth of a pixel still
# catches coordinate-convention errors without rejecting numerical roundoff.
PROJECTION_PARITY_ATOL_PX = 1e-6


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return {
        "count": int(values.size), "nonfinite": int(values.size - finite.size),
        **({"mean": float(finite.mean()), "median": float(np.median(finite)),
            "p90": float(np.percentile(finite, 90)), "p95": float(np.percentile(finite, 95)),
            "fraction_below_2px": float(np.mean(finite < 2))} if finite.size else {}),
    }


def fundamental(a, b, ka, kb):
    rotation = b[:, :3] @ a[:, :3].T
    translation = b[:, 3] - rotation @ a[:, 3]
    length = np.linalg.norm(translation)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Zero/nonfinite baseline: epipolar error is undefined")
    x, y, z = translation / length
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.linalg.inv(kb).T @ cross @ rotation @ np.linalg.inv(ka)


def check_epipolar_convention():
    # Known 3D points projected through translated/rotated cameras must satisfy F.
    a = np.column_stack((np.eye(3), np.zeros(3)))
    angle = .13
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    b = np.column_stack((rotation, [1.2, -.2, .15]))
    ka = np.array([[900., 0, 600.], [0, 920., 450.], [0, 0, 1]])
    kb = np.array([[850., 0, 620.], [0, 880., 440.], [0, 0, 1]])
    xyz = np.array([[-.3, .2, 4], [.8, -.5, 6], [1, .3, 8], [-1., .8, 5]])
    def project(pose, k):
        p = (xyz @ pose[:, :3].T + pose[:, 3]) @ k.T
        return p[:, :2] / p[:, 2:]
    p, q = project(a, ka), project(b, kb)
    f = fundamental(a, b, ka, kb)
    error = np.sqrt(pycolmap.compute_squared_sampson_error(p, q, f))
    assert error.max() < 1e-9
    perturbed = q + [0, 10]
    assert np.min(pycolmap.compute_squared_sampson_error(p, perturbed, f)) > 1
    return float(error.max())


def load(run):
    report = json.loads((run / "run.json").read_text())
    if report["status"] != "completed":
        raise ValueError("Only completed reconstructions can be compared")
    rec = pycolmap.Reconstruction(run / "vidmap/rec")
    data, all_errors, native_difference = {}, [], 0.
    for im in sorted(rec.images.values(), key=lambda row: row.name):
        if not im.has_pose:
            continue
        camera = rec.cameras[im.camera_id]
        if camera.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError("This diagnostic requires pinhole cameras")
        xy = np.array([p.xy for p in im.points2D])
        indices = np.array([i for i, p in enumerate(im.points2D) if p.has_point3D()], dtype=int)
        xyz = np.array([rec.points3D[im.points2D[i].point3D_id].xyz for i in indices]).reshape(-1, 3)
        pose, k = im.cam_from_world().matrix(), camera.calibration_matrix()
        camera_xyz = xyz @ pose[:, :3].T + pose[:, 3]
        if len(indices) and np.any(camera_xyz[:, 2] <= 0):
            raise ValueError("Retained observation behind the camera")
        projected = camera_xyz @ k.T
        projected = projected[:, :2] / projected[:, 2:]
        error = np.linalg.norm(projected - xy[indices], axis=1)
        # Validate actual projection conventions against PyCOLMAP for each image.
        for j in sorted(set([0, len(indices)//2, len(indices)-1])) if len(indices) else []:
            native = im.project_point(xyz[j])
            difference = float(np.max(np.abs(native - projected[j])))
            native_difference = max(native_difference, difference)
            assert difference < PROJECTION_PARITY_ATOL_PX, (im.name, difference)
        errors = np.full(len(xy), np.nan)
        errors[indices] = error
        data[im.name] = {"xy": xy, "errors": errors, "pose": pose, "k": k}
        all_errors.append(error)
    return report, rec, data, summary(np.concatenate(all_errors)), native_difference


def compare(control, candidate, out):
    if out.resolve() in (control.resolve(), candidate.resolve()):
        raise ValueError("Use a separate diagnostics output directory")
    synthetic_error = check_epipolar_convention()
    rows = [load(control), load(candidate)]
    reports, recs, models = [list(items) for items in zip(*[r[:3] for r in rows])]
    for key in ("input_sequence_sha256", "input_content_sha256"):
        assert reports[0][key] == reports[1][key], key
    assert models[0].keys() == models[1].keys()
    dbs = [p / "vidmap/mapper_inputs/database_complete.db" for p in (control, candidate)]
    raw_identity = observation_hashes(dbs[0])
    assert raw_identity == observation_hashes(dbs[1])
    mask_paths = [p / "vidmap/mapper_inputs/lc_masks.json" for p in (control, candidate)]
    assert sha256(mask_paths[0]) == sha256(mask_paths[1])
    masks = {(r["first"], r["second"]): r for r in json.loads(mask_paths[0].read_text())["pairs"]}
    common, per_image = [[], []], []
    for name in models[0]:
        a, b = [m[name] for m in models]
        np.testing.assert_array_equal(a["xy"], b["xy"])
        selected = np.isfinite(a["errors"]) & np.isfinite(b["errors"])
        for i, row in enumerate((a, b)):
            common[i].append(row["errors"][selected])
        per_image.append({"name": name, "common_observations": int(selected.sum()),
                          "control": summary(a["errors"][selected]),
                          "candidate": summary(b["errors"][selected])})
    print("Reprojection computed on identical shared observation IDs", flush=True)

    residuals = [{k: [] for k in ("all", "temporal", "loop")} for _ in models]
    per_pair = []
    with readonly_database(dbs[0]) as db:
        names = dict(db.execute("SELECT image_id,name FROM images"))
        keypoints = {i: np.frombuffer(blob, np.float32).reshape(n, cols)[:, :2].astype(float)
                     for i, n, cols, blob in db.execute("SELECT image_id,rows,cols,data FROM keypoints")}
        for pair_id, n, cols, blob in db.execute("SELECT pair_id,rows,cols,data FROM matches ORDER BY pair_id"):
            if not n:
                continue
            i, j = pycolmap.pair_id_to_image_pair(pair_id)
            first, second = names[i], names[j]
            matches = np.frombuffer(blob, np.uint32).reshape(n, cols)
            assert cols == 2
            p, q = keypoints[i][matches[:, 0]], keypoints[j][matches[:, 1]]
            mask = masks.get((first, second), masks.get((second, first)))
            assert mask is not None and mask["matchCount"] == n
            loop = np.zeros(n, bool)
            loop[mask["loopClosureMatchIndices"]] = True
            pair_result = {"first": first, "second": second, "matches": n,
                           "loop_matches": int(loop.sum())}
            for index, model in enumerate(models):
                a, b = model[first], model[second]
                # Raw database and reconstruction image coordinates must agree.
                np.testing.assert_allclose(a["xy"][matches[:, 0]], p, atol=1e-6, rtol=0)
                np.testing.assert_allclose(b["xy"][matches[:, 1]], q, atol=1e-6, rtol=0)
                f = fundamental(a["pose"], b["pose"], a["k"], b["k"])
                error = np.sqrt(pycolmap.compute_squared_sampson_error(p, q, f))
                assert np.isfinite(error).all()
                for category, select in (("all", np.ones(n, bool)), ("temporal", ~loop), ("loop", loop)):
                    residuals[index][category].append(error[select])
                pair_result[("control", "candidate")[index]] = summary(error)
            per_pair.append(pair_result)
    result = {
        "purpose": "In-sample consistency diagnostics; no independent layout/scale ground truth",
        "command": sys.argv, "script_sha256": sha256(Path(__file__)),
        "pycolmap": pycolmap.__version__, "shared_raw_observations": raw_identity,
        "common_images": len(per_image), "raw_nonempty_pairs": len(per_pair),
        "definitions": {
            "reprojection": "Euclidean pixel distance after pinhole projection. Common uses identical (image name, point2D index) IDs retained by both runs; 3D point associations/track support may differ.",
            "epipolar": "Square root of Sampson error in working-image pixels, using each final camera pair on the exact same raw matches, without run-specific filtering. Loop/temporal labels are native match provenance, not ground truth.",
            "limitations": "Both metrics reuse estimation evidence. Epipolar errors do not determine baseline magnitude or global relative scale. Reprojection can stay low for wrong joins/weak parallax. Do not compare optimizer costs with different penalties or interpret a smoother path as truth. No causal significance from one optimizer draw per setting.",
        },
        "checks": {"synthetic_epipolar_max_error_px": synthetic_error,
                   "native_projection_tolerance_px": PROJECTION_PARITY_ATOL_PX,
                   "native_projection_max_difference_px": [r[4] for r in rows]},
        "runs": [],
    }
    for index, (path, report, rec) in enumerate(zip((control, candidate), reports, recs)):
        result["runs"].append({
            "name": path.name, "role": ("control", "candidate")[index],
            "input_sequence_sha256": report["input_sequence_sha256"],
            "artifact_sha256": {str(p.relative_to(path)): sha256(p) for p in
                                [*sorted((path / "vidmap/rec").glob("*.bin")), path / "primary.glb", dbs[index]]},
            "config": report["config"], "sparse_points": rec.num_points3D(),
            "observations": rows[index][3]["count"],
            "mean_track_length": rows[index][3]["count"] / rec.num_points3D(),
            "own_retained_reprojection_px": rows[index][3],
            "common_retained_reprojection_px": summary(np.concatenate(common[index])),
            "fixed_raw_sampson_px": {k: summary(np.concatenate(v)) for k, v in residuals[index].items()},
            "depth_contributors": report["fusion"]["frames_with_depth"],
            "fusion_acceptance_fraction": report["fusion"]["accepted_depth_pixels"] / report["fusion"]["candidate_depth_pixels"],
            "fusion_caveat": "Native consistency filtering uses each run's solved scales and covisibility neighbours; not a fixed-pair independent score.",
        })
    write_json(out / "metrics.json", result)
    write_json(out / "per_image.json", per_image)
    write_json(out / "per_pair.json", per_pair)
    print(json.dumps({"common_images": len(per_image), "raw_pairs": len(per_pair),
                      "runs": [{k: v for k, v in row.items() if k not in ("config", "artifact_sha256")}
                               for row in result["runs"]]}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--control", type=Path, required=True)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    compare(args.control.resolve(), args.candidate.resolve(), args.out.resolve())
