"""Prepare image copies and publish complete stage directories atomically."""
from contextlib import contextmanager
from pathlib import Path
import os
import tempfile

from .inputs import json_digest, open_photo, require_managed_tree, sha256, unique_rows, write_json

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def preparing_run(out, photos):
    """Only expose a stage to --resume once its first checkpoint is complete."""
    out, photos = out.resolve(), photos.resolve()
    if out.exists() or out.is_relative_to(photos) or photos.is_relative_to(out):
        raise ValueError("Choose a new output directory outside the photo tree.")
    out.parent.mkdir(parents=True, exist_ok=True)
    # A sibling preserves relative input symlinks and keeps the rename on one filesystem.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.preparing-") as folder:
        pending = Path(folder)
        yield pending
        if not (pending / "run.json").is_file():
            raise RuntimeError("Preparation produced no checkpoint")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        pending.rename(out)


def atomic_image(image, path, fmt="JPEG", **options):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".image-", delete=False) as stream:
        pending = Path(stream.name)
    try:
        image.save(pending, format=fmt, **options)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def prepare(source, work, manifest, max_side=1280):
    source, work = source.resolve(), work.resolve()
    if work.is_relative_to(source) or source.is_relative_to(work):
        raise ValueError("Preparation must stay outside the photo tree.")
    require_managed_tree(work)
    work.mkdir(parents=True, exist_ok=True)
    receipts = []
    for row in unique_rows(manifest):
        path = source / row["name"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Photo changed after inventory: {row['name']}")
        raster = open_photo(path, max_side)
        destination = work / "images" / row["image"]
        atomic_image(raster, destination, quality=95, subsampling=0)
        receipts.append({"image": row["image"], "original_name": row["name"],
                         "source_sha256": row["sha256"], "size": list(raster.size),
                         "prepared_sha256": sha256(destination)})
    key = json_digest({"sequence": manifest["sequence_sha256"], "size": max_side,
                       "source": sha256(Path(__file__)), "receipts": receipts})
    write_json(work / "index.json", {"key": key, "receipts": receipts,
                                    "sequence_sha256": manifest["sequence_sha256"]})
    return work
