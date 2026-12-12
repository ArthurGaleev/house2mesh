"""Measure saved identical pairs across CUDA and MPS; approval is a separate review."""
import argparse
import json
from pathlib import Path

import numpy as np

from house2mesh.inputs import write_json, sha256
from house2mesh.omega_compatibility import check_model_settings
from house2mesh.omega_import import collect
from house2mesh.omega_sparse import check_pair


def compare(job_root, reference_dirs, candidate_dir, target, verify_geometry=False):
    job, digest, first, saved, sources = collect(job_root, reference_dirs)
    _, other_digest, second, candidate, candidate_sources = collect(job_root, [candidate_dir])
    if other_digest != digest or not candidate or set(candidate) - set(saved):
        raise ValueError("Comparison requires nonempty identical saved pairs")
    check_model_settings([first, second])
    geometry = None
    if verify_geometry:
        import keystone.refinement as refinement
        import poselib
        geometry = {"mode": "native uncalibrated verify_pair; no camera refinement",
                    "source_sha256": sha256(Path(refinement.__file__)), "poselib": poselib.__version__}
        seeds = {tuple(pair): rank for rank, pair in enumerate(sorted(map(tuple, job["pairs"])))}
    rows = []
    with np.load(Path(job_root) / "observations.npz", allow_pickle=False) as points:
        for k in sorted(candidate):
            i, j = job["pairs"][k]
            values = [check_pair(records[k][0], {"job_sha256": digest, "model": model, "pair": [i,j]},
                                 len(points[str(i)]), len(points[str(j)]))
                      for records, model in ((saved, first), (candidate, second))]
            a, b = [set(map(tuple, v["matches"].tolist())) for v in values]
            row = {"index": k, "images": [i,j], "reference_matches": len(a), "candidate_matches": len(b),
                   "shared_matches": len(a & b), "match_jaccard": len(a & b) / len(a | b) if a | b else 1.,
                   "reference_sha256": saved[k][1]["sha256"], "candidate_sha256": candidate[k][1]["sha256"]}
            for field in ("warp_ab", "warp_ba", "overlap_ab", "overlap_ba"):
                delta = np.abs(values[0][field] - values[1][field])
                row[field + "_abs_delta_p50_p95_max"] = np.percentile(delta, [50,95,100]).tolist()
            if verify_geometry:
                verified = [refinement.verify_pair(points[str(i)].astype(np.float64), points[str(j)].astype(np.float64),
                                                   v["matches"].astype(np.int64), None, seeds[(i,j)]) for v in values]
                sets = [set(map(tuple, v.tolist())) if v is not None else set() for v in verified]
                row["verified_reference_matches"], row["verified_candidate_matches"] = map(len, sets)
                row["verified_shared_matches"] = len(sets[0] & sets[1])
            rows.append(row)
    total_shared = sum(r["shared_matches"] for r in rows)
    total_union = sum(r["reference_matches"] + r["candidate_matches"] - r["shared_matches"] for r in rows)
    report = {"schema": "omega-backend-overlap-v1", "job_sha256": digest,
              "model_identities": [first, second], "source_manifests": sources + candidate_sources,
              "comparison_source_sha256": sha256(Path(__file__)), "accepted": False, "review": None,
              "geometry_check": geometry, "pairs": rows, "summary": {"pairs": len(rows), "shared_match_fraction_of_union": total_shared / total_union if total_union else 1.,
                  "pair_jaccard_min_p50_p95": np.percentile([r["match_jaccard"] for r in rows],[0,50,95]).tolist(),
                  "reference_matches": sum(r["reference_matches"] for r in rows),
                  "candidate_matches": sum(r["candidate_matches"] for r in rows)}}
    if verify_geometry:
        report["summary"].update(
            verified_reference_matches=sum(r["verified_reference_matches"] for r in rows),
            verified_candidate_matches=sum(r["verified_candidate_matches"] for r in rows),
            verified_reference_pairs=sum(r["verified_reference_matches"] > 0 for r in rows),
            verified_candidate_pairs=sum(r["verified_candidate_matches"] > 0 for r in rows),
            changed_pair_acceptance=[r["index"] for r in rows if bool(r["verified_reference_matches"]) != bool(r["verified_candidate_matches"])])
    write_json(target, report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job", type=Path, required=True)
    cli.add_argument("--reference", type=Path, nargs="+", required=True)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--verify-geometry", action="store_true", help="Also use pinned Keystone/PoseLib two-view verification")
    args = cli.parse_args()
    print(json.dumps(compare(args.job, args.reference, args.candidate, args.out, args.verify_geometry)["summary"], indent=2))
