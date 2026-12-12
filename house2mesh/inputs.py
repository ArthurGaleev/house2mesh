"""Immutable, ordered photo inventory. All readable photos are reconstruction inputs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageOps


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile("w", dir=path.parent, prefix="." + path.name,
                                            delete=False, encoding="utf-8")
    try:
        with temporary as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def require_managed_tree(directory: Path) -> None:
    """Reject pre-existing symlinks in a directory the program will write to."""
    if directory.is_symlink():
        raise ValueError(f"Symlink in managed output tree: {directory}")
    if not directory.exists():
        return
    pending = [directory]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError(f"Symlink in managed output tree: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)


def inventory(folder: Path, order_file: Path | None = None) -> dict:
    folder = folder.resolve()
    if not folder.is_dir():
        raise ValueError(f"Photo directory does not exist: {folder}")
    photos = []
    skipped = []
    for path in sorted(folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix()):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError):
                skipped.append({"name": name, "reason": "unavailable symlink target"})
                continue
            if not target.is_relative_to(folder):
                skipped.append({"name": name, "reason": "symlink target outside photo folder"})
                continue
            path = target
        if not path.is_file():
            continue
        if Path(name).suffix.lower() not in EXTENSIONS:
            skipped.append({"name": name, "reason": "unsupported file type"})
            continue
        digest = None
        try:
            digest = sha256(path)
            with Image.open(path) as src:
                w, h = src.size
                if src.width < 12 or src.height < 12:
                    raise ValueError("too small to match")
                src.verify()
            # Reading PNG EXIF can load pixels. Verify on a separate decoder.
            with Image.open(path) as src:
                orientation = int(src.getexif().get(274, 1))
            if orientation in (5, 6, 7, 8):
                w, h = h, w
        except (OSError, ValueError, SyntaxError) as exc:
            row = {"name": name, "reason": str(exc)}
            if digest is not None:
                row["sha256"] = digest
            skipped.append(row)
            continue
        photos.append({"name": name, "sha256": digest, "original_size": [w, h],
                       "image": f"{w}x{h}/{digest}.jpg"})
    count = len({row["sha256"] for row in photos})
    if count < 3:
        raise ValueError(f"At least three distinct readable photos are required. Found {count}.")
    if order_file is not None:
        order = order_file.read_text(encoding="utf-8").splitlines()
        by_name = {row["name"]: row for row in photos}
        if set(order) != by_name.keys() or len(order) != len(by_name):
            raise ValueError("The order manifest must list each readable relative photo path exactly once.")
        photos = [by_name[name] for name in order]
    for index, row in enumerate(photos):
        row["order"] = index
    return {"photos": photos, "skipped": skipped, "unique": count,
            "order_source": "manifest" if order_file is not None else "relative_filename",
            "sequence_sha256": json_digest([row["sha256"] for row in photos]),
            "content_sha256": json_digest(sorted({row["sha256"] for row in photos}))}


def unique_rows(manifest: dict) -> list[dict]:
    """Process exact byte duplicates once, preserving their first place in the sequence."""
    unique = {}
    for row in manifest["photos"]:
        unique.setdefault(row["sha256"], row)
    return list(unique.values())


def open_photo(path: Path, max_side: int) -> Image.Image:
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image
