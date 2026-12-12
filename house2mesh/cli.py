"""Reconstruct a coloured mesh from an ordered folder of photos."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .assets import ROOT
from .legacy import preset
from .pipelines import DEFAULT, OPTIONS, PIPELINES, build_pipeline
from .recipes import STAGE_SCRIPT, render, validate_recipe
from .workflow import execute, stage_command


def list_pipelines(show_all):
    for name, spec in PIPELINES.items():
        if spec.inputs and not show_all:
            continue
        label = name + (" (default)" if name == DEFAULT else "")
        needs = f" [inputs: {', '.join(spec.inputs)}]" if spec.inputs else ""
        print(f"{label:34} {spec.description}{needs}")
    if not show_all:
        print("\nUse './h2m list --all' for pipelines that reuse saved work.")


def parse_inputs(values):
    inputs = {}
    for value in values:
        key, sep, path = value.partition("=")
        if not sep or not path or key in inputs:
            raise ValueError("Each --input must be a unique NAME=PATH")
        inputs[key] = Path(path).expanduser().resolve()
    return inputs


def resolve_config(pipeline, config, overrides):
    """CLI options override a portable JSON config, then pipeline defaults."""
    if config is None:
        return build_pipeline(DEFAULT if pipeline is None else pipeline, overrides)
    path = Path(config).expanduser()
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("A config must be a JSON object")
        if "schema_version" in saved:
            if overrides:
                raise ValueError("Explicit stage recipes cannot take pipeline overrides. Edit their stage arguments.")
            return validate_recipe(saved), saved
        if "pipeline" not in saved:
            raise ValueError("A config must specify a pipeline")
        return build_pipeline(saved.pop("pipeline"), {**saved, **overrides})
    if config in PIPELINES:
        return build_pipeline(config, overrides)
    previous = preset(config)
    if previous:
        name, settings = previous
        return build_pipeline(name, {**settings, **overrides})
    raise ValueError(f"Unknown config {config!r}. Use a JSON file or run './h2m list --all'.")


def parser():
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Example: ./h2m run --photos photos --device cuda --pipeline vidmap --depth-window 7 --dry-run"))
    commands = cli.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("setup", help="Install the default runtimes and verify model weights",
                                description="Build the pinned runtimes and fetch missing weights (about 24 GB).")
    setup.add_argument("--preloaded", action="store_true",
                       help="Require local weights. Packages and source still need network access.")
    setup.add_argument("--gluemap", choices=("pi3", "pi3x", "vggt_omega"), default=None,
                       help="Also install an optional GLUEMAP model")
    catalog = commands.add_parser("list", help="Show pipelines for a new capture")
    catalog.add_argument("--all", action="store_true", help="Include pipelines that need saved inputs")
    run = commands.add_parser("run", help="Reconstruct a mesh or inspect a pipeline", allow_abbrev=False,
                              usage="%(prog)s --photos DIR --device {mps,cuda,cpu} [--pipeline NAME | --config FILE] [options]")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--pipeline", metavar="NAME", help=f"Choose a pipeline from ./h2m list (default: {DEFAULT})")
    source.add_argument("--config", metavar="FILE", help="Load a saved JSON configuration")
    run.add_argument("--photos", type=Path, help="Directory of ordered RGB photos")
    run.add_argument("--device", choices=("mps", "cuda", "cpu"), help="Inference backend")
    run.add_argument("--out", type=Path, help="Run directory (default: output/<pipeline>)")
    run.add_argument("--input", action="append", default=[], metavar="NAME=PATH",
                     help="Supply a named input listed by ./h2m list --all")
    preview = run.add_mutually_exclusive_group()
    preview.add_argument("--dry-run", action="store_true", help="Print stage commands without running them")
    preview.add_argument("--show-config", action="store_true", help="Print resolved settings as reusable JSON")
    run.add_argument("--resume", action="store_true", help="Verify and continue the same workflow")
    options = run.add_argument_group("Pipeline options", "Use --show-config to see the defaults for your pipeline.")
    for group in OPTIONS.values():
        for name, option in group.items():
            options.add_argument("--" + name.replace("_", "-"), type=type(option.default),
                                 choices=option.choices or None, default=argparse.SUPPRESS, help=option.help)
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if not (ROOT / STAGE_SCRIPT).is_file():
            raise ValueError("Use a source checkout or an editable installation (pip install -e .)")
        if args.action == "setup":
            env = os.environ.copy()
            if args.preloaded:
                env["HOUSE2MESH_WEIGHTS_OFFLINE"] = "1"
            return subprocess.run(["sh", "scripts/setup.sh", args.gluemap or "none"],
                                  cwd=ROOT, env=env).returncode
        if args.action == "list":
            list_pipelines(args.all)
            return 0
        overrides = {key: vars(args)[key] for group in OPTIONS.values() for key in group if key in vars(args)}
        recipe, settings = resolve_config(args.pipeline, args.config, overrides)
        if args.show_config:
            print(json.dumps(settings, indent=2, ensure_ascii=False))
            return 0
        if not args.photos or not args.device:
            cli.error("run requires --photos and --device")
        inputs = parse_inputs(args.input)
        photos = args.photos.expanduser().resolve()
        out = (args.out or Path("output") / recipe["id"]).expanduser().resolve()
        plan = render(recipe, photos, out, args.device, inputs)
        if args.dry_run:
            for step in plan:
                print(step["id"] + ": " + shlex.join(stage_command(step, out, args.resume)))
            return 0
        return execute(recipe, plan, photos, out, inputs, args.resume, settings=settings)
    except KeyboardInterrupt:
        print("Stopped. Repeat the run with --resume." if args.action == "run" else "Stopped.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
