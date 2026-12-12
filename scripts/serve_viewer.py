"""Local, read-mostly viewer for saved House2Mesh experiments. No inference."""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "house2mesh/web"
ASSETS = ROOT / ".cache/viewer/three-r180"
APP = "house2mesh-viewer-v1"
VIEWER_MARKS = {"preferred": "★", "comparison": "◇", "diagnostic": "△"}


def read_json(path):
    return json.loads(path.read_text())


def viewer_mark(run):
    """Optional local browsing preference; separate from reconstruction/quality data."""
    path = run / "viewer-mark.json"
    if path.is_symlink():
        return {}
    try:
        value = read_json(path)
        if isinstance(value, dict):
            mark = {"hidden": True} if value.get("hidden") is True else {}
            mark.update({key: value[key] for key in ("title", "note")
                         if isinstance(value.get(key), str)})
            if isinstance(value.get("kind"), str) and value["kind"] in VIEWER_MARKS:
                mark["kind"] = value["kind"]
            return mark
    except (OSError, ValueError, TypeError):
        pass
    return {}


def asset_path(run, name):
    """Only existing files inside this particular run may enter the catalog."""
    if not isinstance(name, str) or not name or "\\" in name:
        return None
    parts = PurePosixPath(name)
    if parts.is_absolute() or ".." in parts.parts:
        return None
    path = run / name
    if path.is_file() and path.resolve().is_relative_to(run.resolve()):
        return path
    return None


def run_records(root):
    """Legacy flat runs plus explicitly declared outputs of new workflows."""
    output = root / "output"
    records = set(output.glob("*/run.json"))
    for workflow in output.glob("*/workflow.json"):
        if workflow.is_symlink() or workflow.parent.is_symlink() or workflow.parent.name.startswith("."):
            continue
        try:
            data = read_json(workflow)
            if data.get("schema_version") != 1 or not isinstance(data.get("steps"), list):
                continue
            for step in data["steps"]:
                name = step.get("output")
                if not isinstance(name, str) or not name or "\\" in name:
                    continue
                relative = PurePosixPath(name)
                if relative.is_absolute() or any(p.startswith(".") for p in relative.parts):
                    continue
                path = workflow.parent.joinpath(*relative.parts)
                if path.resolve() != path.absolute() or not path.resolve().is_relative_to(workflow.parent.resolve()):
                    continue
                record = path / "run.json"
                if record.is_file() and not record.is_symlink():
                    records.add(record)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return sorted(records)


def discover(root=ROOT):
    root = root.resolve()
    experiments, allowed = [], {}
    for record in run_records(root):
        run = record.parent
        run_id = run.relative_to(root / "output").as_posix()
        if run.is_symlink() or record.is_symlink() or run.name.startswith("."):
            continue
        mark = viewer_mark(run)
        if mark.get("hidden"):
            continue
        try:
            data = read_json(record)
            colours_file = run / "display-colours.json"
            colours = read_json(colours_file).get("components", {}) if colours_file.is_file() else {}
            items = []

            def expose(name):
                path = asset_path(run, name)
                if path is None:
                    return None
                url = "/runs/" + quote(run_id, safe="") + "/" + quote(name, safe="/")
                allowed[unquote(url)] = path
                return url

            if isinstance(data.get("components"), list):
                for component in data["components"]:
                    mesh = expose(component.get("asset"))
                    if not mesh:
                        continue
                    cid = str(component["id"])
                    items.append({"id": cid, "name": component.get("name", f"Component {cid}"), "asset": mesh,
                                  "colour_asset": expose(component.get("colour_asset") or colours.get(cid, {}).get("asset")),
                                  "cameras": expose(component.get("cameras")),
                                  "camera_count": component.get("camera_count", len(component.get("registered", []))),
                                  "triangles": component.get("triangles", 0),
                                  "identity": component.get("sha256", mesh),
                                  "upright": component.get("upright", data.get("upright") if cid == "0" else None)})
                title = "Classical · COLMAP + OpenMVS" if data.get("method") == "colmap-openmvs" else data.get("method", run.name)
                camera_kind = "registered"
                camera_count = data.get("registered_inputs", 0)
                note = f"{len(data['components'])} independent camera groups. Components have separate coordinates and scales."
            else:
                mesh = expose(data.get("mesh"))
                if mesh:
                    fusion = data.get("fusion", {})
                    items.append({"id": "0", "name": "Whole capture", "asset": mesh,
                                  "colour_asset": mesh, "cameras": expose(data.get("cameras")),
                                  "camera_count": data.get("registered_inputs", data.get("predicted_cameras", 0)),
                                  "triangles": fusion.get("triangles", 0),
                                  "identity": fusion.get("mesh_sha256", mesh), "upright": data.get("upright")})
                title = "DA3-Streaming" if str(data.get("method", "")).startswith("DA3") else data.get("method", run.name)
                if str(data.get("method", "")).startswith("VidMap + "):
                    title = "VidMap · Native depth" if data.get("config", {}).get("depth_source") == "native" else "VidMap · Conditioned DA3"
                    if data.get("config", {}).get("matcher") == "romav2":
                        title = title.replace("VidMap · ", "VidMap · RoMaV2 · ")
                    if data.get("config", {}).get("matcher") == "romaomega":
                        title = title.replace("VidMap · ", "VidMap · RoMa-Ω · ")
                    window = data.get("config", {}).get("native_depth_window", 1)
                    if window != 1:
                        title += f" · {window}-view priors"
                    if data.get("config", {}).get("calibration") == "geocalib":
                        title += " · GeoCalib"
                    if data.get("config", {}).get("temporal_smoothing", "on") == "off":
                        title += " · No temporal smoothing"
                    elif data.get("config", {}).get("temporal_smoothing") == "ba-only":
                        title += " · BA-only smoothing"
                    elif data.get("config", {}).get("temporal_smoothing") == "gp-only":
                        title += " · GP-only smoothing"
                camera_kind = "optimized" if "registered_inputs" in data else "predicted"
                camera_count = data.get("registered_inputs", data.get("predicted_cameras", 0))
                note = "One estimated coordinate frame. A mesh and predicted cameras do not establish correct placement."
                if "automatic_keyframes" in data:
                    note = f"{data['automatic_keyframes']} automatic keyframes; {camera_count} optimized cameras. Unselected views are not interpolated."
            if str(data.get("method", "")).startswith("Keystone"):
                initial = data.get("initialization", {}).get("config", {})
                matcher = {"romaomega": "RoMa-Ω", "romav2": "RoMaV2", "flexglue": "FlexGlue"}.get(initial.get("matcher"), "VidMap")
                title = f"Keystone · {matcher} {initial.get('native_depth_window', 1)}-view init"
                if data.get("initializer") == "solv3r" or data.get("initialization", {}).get("model") == "solv3r":
                    title = "Keystone · Solv3R init"
                    title += " · LoMa-R" if data.get("config", {}).get("matcher") == "LoMaR" else " · LoMa-B"
                elif data.get("config", {}).get("matcher") == "LoMaR":
                    title += " · LoMa-R"
                if initial.get("temporal_smoothing") == "off":
                    title += " · No smoothing"
                title += f" · {data.get('config', {}).get('refinement_rounds', 5)} rounds"
                camera_kind = "optimized"
                note = f"Native Keystone refinement; {data.get('unique_inputs', 0)} eligible images, {camera_count} optimized cameras. Layout comparison pending."
                if data.get("components"):
                    note += f" {len(data['components'])} independent groups; their relative placement is unverified."
            if str(data.get("method", "")).startswith("VidMap + ") and data.get("config", {}).get("depth_scale_filtering") == "pr70":
                title += " · Depth-scale fix (PR 70)"
            control = data.get("camera_control", {})
            if str(data.get("method", "")).startswith("ImLoc-style") and control.get("config", {}).get("matcher") == "RoMa-Omega":
                initial = (control.get("initialization") or {}).get("config", {})
                prefix = f"VidMap {initial['native_depth_window']}-view" if "native_depth_window" in initial else "Saved cameras"
                if initial.get("temporal_smoothing") == "off":
                    prefix += " · No temporal smoothing"
                title = prefix + f" → Keystone RoMa-Ω · {control['config'].get('refinement_rounds', 5)} rounds → Ω"
                if control['config'].get('refinement_coordinates') == 'conditioned':
                    title += " · Conditioned cameras"
            if data.get("quality") == "globally_distorted":
                note = "Global placement and relative scale are distorted; bent surfaces and misplaced interiors remain."
            note = data.get("result_note", note)
            title = mark.get("title") or title
            if mark.get("kind") in VIEWER_MARKS:
                title = f"{VIEWER_MARKS[mark['kind']]} {title}"
            if mark.get("note"):
                note = mark["note"] + " " + note
            device = data.get("device", "unknown")
            if (data.get("reuse_frontend") and data.get("reuse_depth")
                    and data.get("config", {}).get("depth_source") == "native"):
                device = "CPU (frontend reused)"
            # Intermediate cameras in a workflow need not clutter mesh selection.
            if "/" in run_id and not items:
                continue
            experiments.append({"id": run_id, "title": title, "method": data.get("method", title),
                                "started": data.get("started_utc", ""), "status": data.get("status", "unknown"),
                                "quality": data.get("quality", "unreviewed"), "note": note, "viewer_mark": mark,
                                "inputs": data.get("unique_inputs", data.get("readable_photos", 0)),
                                "camera_count": camera_count, "camera_kind": camera_kind,
                                "seconds": data.get("total_reconstruction_seconds", data.get("elapsed_seconds")),
                                "device": device, "items": items})
        except (OSError, ValueError, KeyError, TypeError):
            # An atomic writer normally avoids this; a partially copied run must
            # not make every other experiment unavailable.
            continue
    experiments.sort(key=lambda item: (item["started"], item["id"]), reverse=True)
    return experiments, allowed


def prepare_assets():
    """Reuse verified local assets; a clean checkout downloads public pinned JS."""
    for entry in read_json(WEB / "three-sources.json"):
        dest = ASSETS / entry["path"]
        candidates = [dest, *(ROOT / "output").glob("*/preview-assets/" + entry["path"])]
        payload = None
        for candidate in candidates:
            if candidate.is_file():
                value = candidate.read_bytes()
                if hashlib.sha256(value).hexdigest() == entry["sha256"]:
                    payload = value
                    break
        if payload is None:
            print("Downloading viewer dependency:", entry["path"], flush=True)
            with urlopen(entry["url"], timeout=45) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise RuntimeError("Viewer dependency checksum mismatch: " + entry["path"])
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != entry["sha256"]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_suffix(dest.suffix + ".tmp")
            pending.write_bytes(payload)
            os.replace(pending, dest)


def identity(root=ROOT):
    return {"app": APP, "project": hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]}


def handler_for(root=ROOT):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            address = unquote(urlsplit(self.path).path)
            if address == "/api/health":
                return self.reply(identity(root))
            if address == "/api/experiments":
                return self.reply({"experiments": discover(root)[0]})
            static = {"/": WEB / "index.html", "/index.html": WEB / "index.html"}
            static.update({"/" + name: WEB / name for name in ["viewer.js", "viewer.css", "rotation-controls.js", "first-person-controls.js"]})
            static.update({"/assets/" + item["path"]: ASSETS / item["path"] for item in read_json(WEB / "three-sources.json")})
            path = static.get(address)
            if path is None:
                path = discover(root)[1].get(address)
            if path is None or not path.is_file():
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            parts = urlsplit(self.path).path.split("/")
            if self.headers.get("Origin") != origin or len(parts) != 5 or parts[1:3] != ["api", "snapshot"]:
                return self.send_error(403)
            run_id, item_id = map(unquote, parts[3:])
            experiment = next((x for x in discover(root)[0] if x["id"] == run_id), None)
            if not experiment or not any(x["id"] == item_id for x in experiment["items"]):
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.send_error(400)
            if not 0 < size <= 20_000_000:
                return self.send_error(400)
            payload = self.rfile.read(size)
            if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
                return self.send_error(400)
            folder = root / "output" / run_id / "previews"
            if folder.is_symlink():
                return self.send_error(403)
            folder.mkdir(exist_ok=True)
            # Component IDs may be arbitrary strings; keep filenames independent
            # of their spelling, and never overwrite a reconstruction artifact.
            component_key = hashlib.sha256(item_id.encode()).hexdigest()[:8]
            target = folder / f"viewer-{component_key}-{time.time_ns()}.png"
            with target.open("xb") as stream:
                stream.write(payload)
            self.reply({"saved": str(target.relative_to(root))})

        def log_message(self, fmt, *args):
            if len(args) > 1 and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)
    return Handler


def check_existing(url):
    try:
        with urlopen(url + "api/health", timeout=1) as response:
            return json.load(response) == identity()
    except (OSError, ValueError):
        return False


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=50777)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--ensure", action="store_true", help="Reuse this viewer, or start it in the background")
    mode.add_argument("--prepare-assets", action="store_true", help="Cache and verify pinned Three.js files and exit")
    args = cli.parse_args()
    if args.prepare_assets:
        prepare_assets()
        print("Verified viewer assets:", ASSETS.relative_to(ROOT))
        return
    url = f"http://127.0.0.1:{args.port}/"
    if check_existing(url):
        print("Viewer already running:", url)
        return
    prepare_assets()
    if args.ensure:
        work = ROOT / ".work"
        work.mkdir(exist_ok=True)
        log_path = work / f"viewer-{args.port}.log"
        with log_path.open("ab") as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--port", str(args.port)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     start_new_session=True)
        for _ in range(40):
            if check_existing(url):
                print("Viewer ready:", url)
                print("Log:", log_path.relative_to(ROOT))
                return
            if child.poll() is not None:
                break
            time.sleep(.15)
        raise SystemExit("Viewer did not start; see " + str(log_path))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for())
    except OSError as exc:
        raise SystemExit(f"Cannot start viewer on {args.port}: {exc}. Choose --port <number>.")
    print("House2Mesh viewer:", url, flush=True)
    print("Saved results only. Ctrl-C stops this server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
