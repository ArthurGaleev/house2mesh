"""Select an exact upstream BA patch without altering the retained VidMap checkout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .inputs import sha256

ROOT = Path(__file__).resolve().parents[1]


def package_hashes(root):
    return {str(p.relative_to(root)): sha256(p) for p in sorted((root / "vidmap").rglob("*"))
            if p.is_file() and p.suffix != ".pyc" and "__pycache__" not in p.parts}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def activate(mode):
    if mode not in ("unpatched", "pr70"):
        raise ValueError("Unknown VidMap depth-scale filtering variant")
    if any(name == "vidmap" or name.startswith("vidmap.") for name in sys.modules):
        raise RuntimeError("Select the VidMap variant before importing native modules")
    base = ROOT / "vendor/vidmap"
    base_hashes = package_hashes(base)
    revision = subprocess.check_output(["git", "-C", str(base), "rev-parse", "HEAD"], text=True).strip()
    identity = {"variant": mode, "base_revision": revision, "base_package_sha256": digest(base_hashes)}
    if mode == "unpatched":
        return identity
    pin = json.loads((ROOT / "runtime/vidmap/pr70.json").read_text())
    patch = ROOT / "runtime/vidmap/patches/pr70.patch"
    if revision != pin["base_revision"] or sha256(patch) != pin["patch_sha256"]:
        raise ValueError("Pinned PR #70 patch or base revision changed")
    for name, expected in pin["base_sha256"].items():
        if base_hashes[name] != expected:
            raise ValueError("PR #70 base file changed: " + name)
    identity.update(head_revision=pin["head_revision"], patch_sha256=pin["patch_sha256"], url=pin["url"])
    root = ROOT / ".work/vidmap-patches" / ("pr70-" + digest(identity)[:20])
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix="pr70-build-", dir=root.parent))
        try:
            shutil.copytree(base / "vidmap", temporary / "vidmap", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (temporary / "tests").mkdir()
            (temporary / "third_party").symlink_to(base / "third_party", target_is_directory=True)
            subprocess.run(["patch", "--batch", "--forward", "-p1", "-i", str(patch)], cwd=temporary, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            temporary.rename(root)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    changed = package_hashes(root)
    expected_changed = set(pin["base_sha256"])
    if set(changed) != set(base_hashes) or {n for n in changed if changed[n] != base_hashes[n]} != expected_changed:
        raise ValueError("Patched runtime differs outside the two upstream BA files")
    for name, expected in pin["head_git_blobs"].items():
        content = (root / name).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if blob != expected:
            raise ValueError("Runtime does not match pinned upstream PR file: " + name)
    if (root / "third_party").resolve() != base / "third_party":
        raise ValueError("Patched runtime must use the same pinned model sources")
    identity.update(runtime_root=str(root), runtime_package_sha256=digest(changed),
                    changed_files=sorted(expected_changed), upstream_test=str(root / "tests/test_ba_depth_masks.py"),
                    original_vendor_unchanged=True)
    sys.path.insert(0, str(root))
    os.environ["PYTHONPATH"] = str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")
    return identity
