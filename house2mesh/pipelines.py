"""Compose native reconstruction stages and resolve portable experiment settings."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .recipes import validate_recipe

DEFAULT = "vidmap-keystone-omega"
DEFAULT_VOXEL = 0.04


@dataclass(frozen=True)
class Pipeline:
    description: str
    stages: tuple[str, ...]
    inputs: tuple[str, ...] = ()


PIPELINES = {
    DEFAULT: Pipeline("VidMap → Keystone → RoMa-Ω depth", ("vidmap", "keystone", "omega")),
    "vidmap-omega": Pipeline("VidMap → RoMa-Ω depth", ("vidmap", "omega")),
    "vidmap": Pipeline("VidMap cameras and depth", ("vidmap",)),
    "gluemap": Pipeline("GLUEMAP → RoMa-Ω depth", ("gluemap", "omega")),
    "solv3r-keystone": Pipeline("Solv3R → Keystone → DA3 depth", ("solv3r", "keystone")),
    "da3": Pipeline("Depth Anything 3 Streaming", ("da3",)),
    "classical": Pipeline("COLMAP and OpenMVS on CPU", ("classical",)),
    "omega": Pipeline("RoMa-Ω depth from exported cameras", ("omega",), ("cameras",)),
    "keystone": Pipeline("Refine saved cameras → DA3 depth", ("keystone",), ("seed",)),
    "keystone-omega": Pipeline("Refine saved cameras → RoMa-Ω depth", ("keystone", "omega"), ("seed",)),
    "gluemap-reference": Pipeline("GLUEMAP in shared export units → RoMa-Ω depth",
                                  ("gluemap", "omega"), ("reference",)),
    "sparse-omega": Pipeline("Import sparse RoMa-Ω → Keystone → RoMa-Ω depth",
                             ("sparse", "omega"), ("seed", "omega_import", "dense_cache", "meshing_reference")),
    "continue-omega": Pipeline("Finish sparse matching → Keystone → RoMa-Ω depth",
                               ("continue", "sparse", "omega"), ("seed", "continuation", "dense_cache", "meshing_reference")),
}

INPUTS = {
    "cameras": "Exported camera run",
    "seed": "VidMap or GLUEMAP camera run",
    "reference": "Camera run defining shared meshing units",
    "omega_import": "Verified sparse RoMa-Ω import request",
    "continuation": "Saved sparse matching job",
    "dense_cache": "Compatible dense matching cache",
    "meshing_reference": "Keystone run defining shared meshing units",
}


@dataclass(frozen=True)
class Option:
    default: str | int | float
    help: str
    choices: tuple[str, ...] = ()

    def check(self, name, value):
        if self.choices:
            valid = value in self.choices
        elif isinstance(self.default, int):
            valid = type(value) is int and value > 0
        else:
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
        if not valid:
            expected = ", ".join(self.choices) or ("a positive integer" if isinstance(self.default, int)
                                                  else "a positive finite number")
            raise ValueError(f"Invalid --{name.replace('_', '-')} value {value!r}. Expected {expected}.")


# These groups drive both CLI help and JSON validation. Only active groups are resolved.
OPTIONS = {
    "vidmap": {
        "matcher": Option("romaomega", "VidMap feature matcher", ("romaomega", "romav2", "flexglue")),
        "calibration": Option("da3", "Camera calibration", ("da3", "geocalib")),
        "depth_window": Option(5, "Odd number of views for VidMap depth priors"),
        "temporal_smoothing": Option("off", "Temporal priors in global positioning and bundle adjustment",
                                     ("on", "off", "gp-only", "ba-only")),
        "depth_scale_filtering": Option("native", "Bundle adjustment depth masks", ("native", "pr70")),
    },
    "vidmap_mesh": {
        "depth_source": Option("native", "Depth for the VidMap mesh", ("native", "conditioned")),
    },
    "gluemap": {
        "model": Option("vggt_omega", "GLUEMAP backbone", ("vggt_omega", "pi3x", "pi3")),
        "working_max_side": Option(1920, "Longest side of GLUEMAP input images"),
    },
    "refinement": {
        "refinement_rounds": Option(5, "Keystone optimization rounds"),
        "refinement_coordinates": Option("conditioned", "Keystone coordinates", ("conditioned", "native")),
    },
    "keystone": {
        "keystone_matcher": Option("loma-b", "Keystone feature matcher", ("loma-b", "loma-r")),
    },
    "seed": {
        "initializer": Option("colmap", "Input camera format for Keystone", ("colmap", "gluemap")),
    },
    "joins": {
        "gluemap_join_filter": Option("none", "Filter cross-component matches", ("none", "dg")),
    },
    "conditioned": {
        "conditioned_window": Option(12, "Number of views for camera-conditioned DA3 depth"),
    },
    "omega": {
        "neighbours": Option(12, "RoMa-Ω depth neighbours (4–12)"),
        "depth_max_side": Option(504, "Longest side of the depth grid (at least 14)"),
        "depth_workers": Option(4, "Maximum concurrent CPU depth views (1 for serial)"),
    },
    "fusion": {
        "voxel": Option(DEFAULT_VOXEL, "Final fusion voxel size in reconstruction units"),
    },
    "da3": {
        "chunk_size": Option(30, "Frames per streaming chunk"),
        "overlap": Option(15, "Frames shared between chunks"),
    },
}


def resolve_options(name, overrides):
    """Reject unused flags, including flags for disabled branches of a pipeline."""
    if not isinstance(name, str) or name not in PIPELINES:
        raise ValueError(f"Unknown pipeline {name!r}. Run './h2m list --all' for available methods.")
    pipeline = PIPELINES[name]
    groups = list(pipeline.stages)
    if pipeline.stages[-1] not in ("classical", "da3"):
        groups.append("fusion")
    if "keystone" in groups or "sparse" in groups:
        groups.append("refinement")
    if "keystone" in groups and "seed" in pipeline.inputs:
        groups.append("seed")
        if overrides.get("initializer") == "gluemap":
            groups.append("joins")
    if name == "vidmap":
        groups.append("vidmap_mesh")
    if pipeline.stages[-1] == "keystone" or overrides.get("depth_source") == "conditioned":
        groups.append("conditioned")
    specs = {k: v for group in groups for k, v in OPTIONS.get(group, {}).items()}
    unused = set(overrides) - set(specs)
    if unused:
        flags = ", ".join("--" + key.replace("_", "-") for key in sorted(unused))
        raise ValueError(f"{name} does not use {flags} with these settings.")
    values = {k: overrides.get(k, v.default) for k, v in specs.items()}
    for key, value in values.items():
        specs[key].check(key, value)
    if values.get("depth_window", 1) % 2 == 0:
        raise ValueError("--depth-window must be odd")
    if values.get("conditioned_window", 3) < 3:
        raise ValueError("--conditioned-window must be at least 3")
    if not 4 <= values.get("neighbours", 12) <= 12 or values.get("depth_max_side", 14) < 14:
        raise ValueError("Use 4–12 neighbours and --depth-max-side of at least 14")
    if "overlap" in values and values["overlap"] >= values["chunk_size"]:
        raise ValueError("--overlap must be smaller than --chunk-size")
    return values


def build_pipeline(name, overrides):
    """Build an explicit recipe. Only the final fusion uses the requested voxel."""
    settings = resolve_options(name, overrides)
    pipeline = PIPELINES[name]
    stages = pipeline.stages
    steps = []

    def add(label, launcher, *args):
        steps.append({"id": label, "launcher": launcher, "args": list(map(str, args))})

    def output(label):
        return ("--out", "{out}/" + label, "--device", "{device}")

    photos = ("--photos", "{photos}")
    voxel = settings.get("voxel")
    camera_run = "{cameras}"
    if "vidmap" in stages:
        export = (("--depth-source", settings["depth_source"],
                   "--depth-window", settings.get("conditioned_window", 12), "--voxel", voxel)
                  if name == "vidmap" else ("--camera-only",))
        add("vidmap", "reconstruct-vidmap", *photos, *output("vidmap"),
            "--matcher", settings["matcher"], "--calibration", settings["calibration"],
            "--native-depth-window", settings["depth_window"],
            "--temporal-smoothing", settings["temporal_smoothing"],
            "--depth-scale-filtering", "unpatched" if settings["depth_scale_filtering"] == "native" else "pr70",
            *export)
        camera_run = "{out}/vidmap"
    if "gluemap" in stages:
        reference = ("--meshing-reference", "{reference}") if "reference" in pipeline.inputs else ()
        add("cameras", "reconstruct-gluemap", *photos, *output("cameras"), "--model", settings["model"],
            "--working-max-side", settings["working_max_side"], "--voxel", DEFAULT_VOXEL, "--camera-only", *reference)
        camera_run = "{out}/cameras"
    if "keystone" in stages:
        initializer = settings.get("initializer", "colmap")
        initial = ("--init-run", "{seed}" if "seed" in pipeline.inputs else camera_run)
        if "solv3r" in stages:
            initializer, initial = "solv3r", ()
        camera_only = ("--camera-only",) if "omega" in stages else ()
        add("keystone", "reconstruct-keystone", *photos, "--initializer", initializer, *initial, *output("keystone"),
            "--matcher", settings["keystone_matcher"], "--refinement-rounds", settings["refinement_rounds"],
            "--refinement-coordinates", settings["refinement_coordinates"],
            "--gluemap-join-filter", settings.get("gluemap_join_filter", "none"),
            "--depth-window", settings.get("conditioned_window", 12),
            "--voxel", DEFAULT_VOXEL if camera_only else voxel, *camera_only)
        camera_run = "{out}/keystone"
    if "sparse" in stages:
        request = "{omega_import}"
        if "continue" in stages:
            add("matching", "continue-omega", "--run", "{continuation}", *output("matching"))
            request = "{out}/matching/import.json"
        add("keystone", "reconstruct-keystone", *photos, "--init-run", "{seed}", *output("keystone"),
            "--matcher", "romaomega", "--omega-import", request,
            "--refinement-rounds", settings["refinement_rounds"],
            "--refinement-coordinates", settings["refinement_coordinates"],
            "--meshing-reference-run", "{meshing_reference}", "--camera-only")
        camera_run = "{out}/keystone"
    if "omega" in stages:
        cache = ("--reuse-matches-from", "{dense_cache}") if "dense_cache" in pipeline.inputs else ()
        add("mesh", "reconstruct-imloc", *photos, "--camera-run", camera_run, *output("mesh"), *cache,
            "--neighbours", settings["neighbours"], "--depth-max-side", settings["depth_max_side"],
            "--depth-workers", settings["depth_workers"], "--voxel", voxel)
    if "da3" in stages:
        add("reconstruction", "reconstruct-da3", *photos, *output("reconstruction"),
            "--chunk-size", settings["chunk_size"], "--overlap", settings["overlap"])
    if "classical" in stages:
        add("reconstruction", "reconstruct", *photos, "--out", "{out}/reconstruction")

    recipe = validate_recipe({"schema_version": 1, "id": name, "steps": steps,
                              "inputs": {k: INPUTS[k] for k in pipeline.inputs}})
    return recipe, {"pipeline": name, **settings}
