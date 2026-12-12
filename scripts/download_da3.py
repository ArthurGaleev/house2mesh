"""Download public, pinned inference weights; no photo data or account required."""
from pathlib import Path
import hashlib
import json
import os
import urllib.request
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import get_hf_file_metadata, hf_hub_url

from house2mesh.assets import model_path

ROOT = Path(__file__).resolve().parents[1]
sources = json.loads((ROOT / "runtime/da3/sources.json").read_text())
dest = model_path("da3-streaming")
dest.mkdir(parents=True, exist_ok=True)
model = sources["da3_weights"]
for name in ("config.json", "model.safetensors"):
    target = dest / name
    expected_sha256 = model["files_sha256"][name]
    if target.is_file():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise ValueError("Existing DA3 checkpoint hash differs: " + name)
        print("Verified", name, flush=True)
        continue
    if os.environ.get("HOUSE2MESH_WEIGHTS_OFFLINE") == "1":
        raise FileNotFoundError("Preload pinned DA3 weight: " + str(target))
    print("Downloading", name, flush=True)
    url = hf_hub_url(model["repository"], name, revision=model["revision"])
    metadata = get_hf_file_metadata(url, token=False)
    if name == "config.json":
        temporary = target.with_suffix(".partial")
        urllib.request.urlretrieve(url, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("Downloaded DA3 config hash differs")
        temporary.replace(target)
        continue
    # Validated HTTP ranges avoid a stalled Xet transfer on this connection.
    chunk = 32 * 1024**2
    parts = dest / ".download-parts"
    parts.mkdir(exist_ok=True)
    old = dest / "model.safetensors.part"
    if old.exists():
        with old.open("rb") as stream:
            for i in range(old.stat().st_size // chunk):
                part = parts / f"{i:06d}"
                block = stream.read(chunk)
                if not part.exists():
                    part.write_bytes(block)

    def download(i):
        start = i * chunk
        end = min(start + chunk, metadata.size) - 1
        part = parts / f"{i:06d}"
        if part.exists() and part.stat().st_size == end - start + 1:
            return i
        pending = part.with_suffix(".tmp")
        for attempt in range(12):
            offset = pending.stat().st_size if pending.exists() else 0
            if offset == end - start + 1:
                break
            request = urllib.request.Request(url + f"?download=true&part={i}&offset={offset}",
                                             headers={"Range": f"bytes={start + offset}-{end}"})
            try:
                with urllib.request.urlopen(request, timeout=20) as response, pending.open("ab") as stream:
                    expected = f"bytes {start + offset}-{end}/{metadata.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError("Server did not honour requested checkpoint range")
                    began = time.monotonic()
                    while block := response.read1(1024**2):
                        stream.write(block)
                        # Resume slow/trickling connections rather than holding a worker indefinitely.
                        if time.monotonic() - began > 45:
                            break
            except (OSError, TimeoutError):
                if attempt == 11:
                    raise
        if pending.stat().st_size != end - start + 1:
            raise RuntimeError("Incomplete checkpoint range")
        pending.replace(part)
        return i

    count = (metadata.size + chunk - 1) // chunk
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download, i) for i in range(count)]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 10 == 0 or n == count:
                print(f"Checkpoint parts ready: {n}/{count}", flush=True)
    digest = hashlib.sha256()
    with old.open("wb") as stream:
        for i in range(count):
            with (parts / f"{i:06d}").open("rb") as source:
                while block := source.read(4 * 1024**2):
                    stream.write(block); digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise RuntimeError("Checkpoint SHA256 differs from the pinned Hub metadata")
    old.replace(target)
    for part in parts.iterdir():
        part.unlink()
    parts.rmdir()
salad = dest / "dino_salad.ckpt"
if not salad.exists():
    if os.environ.get("HOUSE2MESH_WEIGHTS_OFFLINE") == "1":
        raise FileNotFoundError("Preload pinned SALAD weight: " + str(salad))
    urllib.request.urlretrieve(sources["salad_weights"]["url"], salad)
with salad.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != sources["salad_weights"]["sha256"]:
        raise ValueError("SALAD checkpoint hash differs")
record = {"sources": sources, "assets": {}}
for name in ("config.json", "model.safetensors", "dino_salad.ckpt"):
    path = dest / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    record["assets"][name] = {"sha256": digest, "bytes": path.stat().st_size}
(dest / "identity.json").write_text(json.dumps(record, indent=2) + "\n")
print("Weight identities saved", flush=True)
