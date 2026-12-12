"""Resolve built-in recipes and render their stages without loading a model."""
from __future__ import annotations

import json
from pathlib import Path
import re
import string

from .assets import ROOT

DEFAULT = "preferred-house"
CONFIGS = ROOT / "configs"
STAGE_SCRIPT = Path("scripts/stage.sh")
RUNTIMES = {
    "continue-omega": ".venv-vidmap/bin/python",
    "reconstruct": ".pixi/envs/default/bin/python",
    "reconstruct-da3": ".venv-da3/bin/python",
    "reconstruct-vidmap": ".venv-vidmap/bin/python",
    "reconstruct-keystone": ".venv-keystone/bin/python",
    "reconstruct-gluemap": ".venv-gluemap/bin/python",
    "reconstruct-imloc": ".venv-vidmap/bin/python",
}
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")


def recipes(include_experiments=False):
    """List primary recipes first, then optional comparisons and reuse jobs."""
    paths = sorted(CONFIGS.glob("*.json"), key=lambda p: (p.stem != DEFAULT, p.stem))
    if include_experiments:
        paths.extend(sorted((CONFIGS / "experiments").glob("*.json")))
    for path in paths:
        yield load_recipe(path)


def resolve_recipe(value):
    """Accept a short built-in name or an explicit JSON path."""
    if NAME.fullmatch(value):
        for directory in (CONFIGS, CONFIGS / "experiments"):
            path = directory / (value + ".json")
            if path.is_file():
                return path
        raise ValueError(f"Unknown recipe {value!r}. Run './h2m list --all' to see available names.")
    path = Path(value).expanduser().resolve()
    # Preserve commands from before the three primary recipes moved up one level.
    if not path.exists() and path.parent == CONFIGS / "experiments" and (CONFIGS / path.name).is_file():
        return CONFIGS / path.name
    return path


def load_recipe(path):
    recipe = json.loads(path.read_text())
    allowed = {"schema_version", "id", "description", "notes", "requires", "inputs", "steps", "result_notes"}
    if not isinstance(recipe, dict) or set(recipe) - allowed or recipe.get("schema_version") != 1:
        raise ValueError("Unsupported recipe schema or unknown fields")
    if not isinstance(recipe.get("id"), str) or not NAME.fullmatch(recipe["id"]):
        raise ValueError("Invalid recipe id")
    inputs = recipe.get("inputs", {})
    if not isinstance(inputs, dict) or any(not isinstance(k, str) or not NAME.fullmatch(k) or k in ("photos", "out", "device")
                                          or not isinstance(v, str) for k, v in inputs.items()):
        raise ValueError("Recipe inputs must be named path descriptions")
    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Recipe needs explicit steps")
    seen = set()
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"id", "launcher", "args"}:
            raise ValueError("Each step needs id, launcher and args")
        if not isinstance(step["id"], str) or not NAME.fullmatch(step["id"]) or step["id"] in seen:
            raise ValueError("Invalid or duplicate step id")
        seen.add(step["id"])
        if not isinstance(step["launcher"], str) or step["launcher"] not in RUNTIMES:
            raise ValueError("Unknown stage launcher")
        args = step["args"]
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError("Step args must be strings, not a shell command")
        if args.count("--out") != 1 or args[-1] == "--out":
            raise ValueError("Each step must declare one output")
        if any(x in args for x in ("--resume", "--prepare-only", "--preflight-only")):
            raise ValueError("Resume/preflight flags belong to execution, not a fresh-run recipe")
    return recipe


def render(recipe, photos, out, device, inputs, root=ROOT):
    photos, out, root = Path(photos).resolve(), Path(out).resolve(), Path(root).resolve()
    inputs = {key: Path(value).resolve() for key, value in inputs.items()}
    if all(step["launcher"] == "reconstruct" for step in recipe["steps"]) and device != "cpu":
        raise ValueError("The classical recipe runs on CPU; select --device cpu")
    unknown = set(inputs) - set(recipe.get("inputs", {}))
    missing = set(recipe.get("inputs", {})) - set(inputs)
    if unknown or missing:
        raise ValueError(f"Recipe inputs: missing={sorted(missing)}, unknown={sorted(unknown)}")
    values = {"photos": str(photos), "out": str(out), "device": device,
              **{k: str(v) for k, v in inputs.items()}}
    formatter = string.Formatter()
    plan = []
    used_outputs = set()
    for step in recipe["steps"]:
        args = []
        for token in step["args"]:
            for _, key, spec, conversion in formatter.parse(token):
                if key is not None and (key not in values or spec or conversion):
                    raise ValueError("Unknown or nonliteral recipe placeholder: " + str(key))
            args.append(token.format_map(values))
        stage_out = Path(args[args.index("--out") + 1]).resolve()
        if (stage_out == out or not stage_out.is_relative_to(out)
                or any(stage_out.is_relative_to(p) or p.is_relative_to(stage_out) for p in used_outputs)):
            raise ValueError("Steps need distinct output directories inside the workflow")
        if any(part.startswith(".") for part in stage_out.relative_to(out).parts):
            raise ValueError("Hidden stage output directories are not supported")
        if stage_out.is_relative_to(photos) or photos.is_relative_to(stage_out):
            raise ValueError("Step outputs must not overlap original photos")
        used_outputs.add(stage_out)
        launcher = step["launcher"]
        stage = "classical" if launcher == "reconstruct" else launcher.removeprefix("reconstruct-")
        plan.append({"id": step["id"], "launcher": step["launcher"],
                     "output": stage_out.relative_to(out).as_posix(),
                     "command": [str(root / STAGE_SCRIPT), stage, *args]})
    return plan
