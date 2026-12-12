"""Explicit, identity-bound approval of a measured CUDA/MPS FP32 overlap."""
import json
from pathlib import Path

from .inputs import json_digest, sha256

RUNTIME_FIELDS = {"torch", "cuda", "device_type", "worker_source_sha256", "cuda_allocator_config"}


def check_model_settings(models):
    if len(models) != 2 or {m.get("device_type") for m in models} != {"cuda", "mps"}:
        raise ValueError("Expected exactly one audited CUDA and MPS model")
    settings = [{k: v for k, v in m.items() if k not in RUNTIME_FIELDS} for m in models]
    if settings[0] != settings[1]:
        raise ValueError("Model weights, source, adapter or matching settings differ")
    for m in models:
        if (m.get("precision") != "fp32" or m.get("weight_dtype") != "float32"
                or m.get("resolutions") != [800, 1280] or m.get("bidirectional") is not True
                or m.get("microbatch") != 1 or m.get("tf32") is not False):
            raise ValueError("Only full precise FP32 backend compatibility is supported")


def read_backend_audit(path, job_sha256):
    path = Path(path)
    audit = json.loads(path.read_text())
    if (audit.get("schema") != "omega-backend-overlap-v1"
            or audit.get("job_sha256") != job_sha256
            or audit.get("accepted") is not True or not audit.get("review")
            or not audit.get("pairs")):
        raise ValueError("Backend audit is unapproved, empty or belongs to another job")
    models = audit["model_identities"]
    check_model_settings(models)
    return {json_digest(m): m for m in models}, {"path": str(path.resolve()), "sha256": sha256(path)}
