"""Reconstruct a coloured mesh from an ordered folder of photos."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .assets import ROOT
from .recipes import DEFAULT, STAGE_SCRIPT, load_recipe, recipes, render, resolve_recipe
from .workflow import execute, stage_command


def list_recipes(show_all):
    for recipe in recipes(show_all):
        name = recipe["id"]
        if name == DEFAULT:
            name += " (default)"
        needs = ", ".join(recipe.get("inputs", {}))
        suffix = f" [inputs: {needs}]" if needs else ""
        print(f"{name:32} {recipe.get('description', '')}{suffix}")
    if not show_all:
        print("\nUse './h2m list --all' for comparisons and recipes that reuse saved work.")


def parse_inputs(values):
    inputs = {}
    for value in values:
        key, sep, path = value.partition("=")
        if not sep or not path or key in inputs:
            raise ValueError("Each --input must be a unique NAME=PATH")
        inputs[key] = Path(path).expanduser().resolve()
    return inputs


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, epilog=(
        "Example: ./h2m run --photos photos --out output/house --device cuda --dry-run"))
    commands = cli.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("setup", help="Install the default runtimes and verify model weights",
                                description="Build the pinned runtimes and fetch missing weights (about 24 GB).")
    setup.add_argument("--preloaded", action="store_true",
                       help="Require local weights. Packages and source still need network access.")
    setup.add_argument("--gluemap", choices=("pi3", "pi3x", "vggt_omega"), default=None,
                       help="Also install an optional GLUEMAP model")
    catalog = commands.add_parser("list", help="Show recommended recipes")
    catalog.add_argument("--all", action="store_true", help="Include experimental and reuse recipes")
    run = commands.add_parser("run", help="Reconstruct a mesh or preview the commands")
    run.add_argument("--photos", type=Path, required=True, help="Directory of ordered RGB photos")
    run.add_argument("--out", type=Path, required=True, help="Workflow directory outside the photos")
    run.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True, help="Inference backend")
    run.add_argument("--config", default=DEFAULT, metavar="ID_OR_PATH",
                     help=f"Recipe name or JSON path (default: {DEFAULT})")
    run.add_argument("--input", action="append", default=[], metavar="NAME=PATH",
                     help="Additional named input for a reuse recipe")
    run.add_argument("--dry-run", action="store_true", help="Print commands without writing any files")
    run.add_argument("--resume", action="store_true", help="Verify and continue the same workflow")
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
            list_recipes(args.all)
            return 0
        recipe = load_recipe(resolve_recipe(args.config))
        inputs = parse_inputs(args.input)
        photos, out = args.photos.expanduser().resolve(), args.out.expanduser().resolve()
        plan = render(recipe, photos, out, args.device, inputs)
        if args.dry_run:
            for step in plan:
                print(step["id"] + ": " + shlex.join(stage_command(step, out, args.resume)))
            return 0
        return execute(recipe, plan, photos, out, inputs, args.resume)
    except KeyboardInterrupt:
        if args.action == "run":
            print("Stopped. Resume manually with the same arguments and --resume.", file=sys.stderr)
        else:
            print("Stopped.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
