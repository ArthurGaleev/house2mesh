"""Import a complete, audited sparse Ω job into the ordinary Keystone stages."""
import json
from pathlib import Path

from .inputs import json_digest, sha256, write_json
from .omega_import import assemble


def read_request(path):
    path = Path(path).resolve()
    request = json.loads(path.read_text())
    if set(request) != {"schema", "job", "results", "backend_audit"} or request["schema"] != "keystone-omega-import-v1":
        raise ValueError("Unknown Omega import request")
    if not isinstance(request["results"], list) or not request["results"]:
        raise ValueError("Omega import needs result directories")
    def resolve(value):
        return (path.parent / value).resolve()
    return resolve(request["job"]), [resolve(p) for p in request["results"]], (
        resolve(request["backend_audit"]) if request["backend_audit"] else None)


def check_job_inputs(job_root, out, report):
    job = json.loads((job_root / "job.json").read_text())
    digest = json_digest(job)
    if json.loads((job_root / "identity.json").read_text())["job_sha256"] != digest:
        raise ValueError("Omega job identity changed")
    for key in ("input_sequence_sha256", "input_content_sha256"):
        if job[key] != report[key]:
            raise ValueError("Omega job uses different original photos")
    names = sorted(row["image"].removeprefix("inputs/") for row in json.loads((out / "frame_map.json").read_text()))
    if names != [row["name"] for row in job["images"]]:
        raise ValueError("Omega job and initializer have different prepared image order")
    for row in job["images"]:
        name = "inputs/" + row["name"]
        if report["input_artifacts_sha256"].get(name) != row["sha256"] or sha256(out / name) != row["sha256"]:
            raise ValueError("Omega observations belong to different prepared pixels")
    if job["detector"]["count"] != report["config"]["num_keypoints"] or job["detector"]["name"] != "DaD":
        raise ValueError("Omega fixed observation contract differs")
    return job, digest


def import_matching(request, out, report):
    request = request.resolve()
    job_root, results, audit = read_request(request)
    job, digest = check_job_inputs(job_root, out, report)
    target = out / "keystone/house_matches.h5"
    receipt = assemble(job_root, results, target, backend_audit=audit)
    if receipt["images"] != len(job["images"]) or receipt["pairs"] != len(job["pairs"]):
        raise ValueError("Omega import must contain the complete original graph")
    write_json(out / "keystone/pairs.json", job["pairs"])
    files = {name: sha256(out / name) for name in (
        "keystone/house_matches.h5", "keystone/house_matches.import.json", "keystone/pairs.json")}
    report["matching_import"] = {
        "request": str(request), "request_sha256": sha256(request), "job_sha256": digest,
        "job": str(job_root), "job_file_sha256": sha256(job_root / "job.json"),
        "observations_sha256": job["observations_sha256"],
        "backend_audit": {"path": str(audit), "sha256": sha256(audit)} if audit else None,
        "source_manifests": receipt["source_manifests"], "files_sha256": files,
        "images": receipt["images"], "pairs": receipt["pairs"], "matches": receipt["matches"],
        "model_identity": receipt["model_identity"],
        "policy": "Original pair graph and fixed DaD observations; complete verified Omega matches; fresh native verification/refinement."}
    report["matching_signature"] = json_digest({"job": digest, "model": receipt["model_identity"]})
    report["config"]["sparse_matching"] = job["matching"]
    report["completed_stages"] = ["retrieval", "matching"]
    report["stage_seconds"] = {"retrieval": 0., "matching": 0.}
    print(f"Imported complete Ω graph: {receipt['images']} images, {receipt['pairs']} pairs, {receipt['matches']} matches", flush=True)


def check_import(request, out, report):
    saved = report.get("matching_import")
    if not saved or str(request.resolve()) != saved["request"] or sha256(request) != saved["request_sha256"]:
        raise ValueError("Omega import request changed")
    job_root, _, audit = read_request(request)
    if sha256(job_root / "job.json") != saved["job_file_sha256"] or sha256(job_root / "observations.npz") != saved["observations_sha256"]:
        raise ValueError("Omega job or observations changed")
    if audit and sha256(audit) != saved["backend_audit"]["sha256"]:
        raise ValueError("Omega backend audit changed")
    for row in saved["source_manifests"]:
        if sha256(Path(row["manifest"])) != row["sha256"]:
            raise ValueError("Imported Omega source manifest changed")
    for name, digest in saved["files_sha256"].items():
        if sha256(out / name) != digest:
            raise ValueError("Imported Omega matching artifact changed: " + name)
