"""Translate existing --config IDs into pipeline settings for old command lines."""
from pathlib import Path

from .recipes import CONFIGS

# Matched-resolution comparisons used the scale of a separate camera export.
_KEYSTONE_VOXEL = 0.039843355946482105
_ONE_VIEW = {"depth_window": 1, "temporal_smoothing": "on"}
_NATIVE = {"refinement_coordinates": "native"}

PRESETS = {
    "classical": ("classical", {}),
    "preferred-house": ("vidmap-keystone-omega", {"voxel": _KEYSTONE_VOXEL}),
    "vidmap-omega-dense": ("vidmap-omega", {"voxel": 0.038942001372527235}),
    "vidmap-omega-w5-pr70": ("vidmap", {"depth_scale_filtering": "pr70"}),
    "vidmap-omega-original": ("vidmap", _ONE_VIEW),
    "vidmap-conditioned": ("vidmap", {**_ONE_VIEW, "matcher": "flexglue", "depth_source": "conditioned"}),
    "vidmap-flexglue": ("vidmap", {**_ONE_VIEW, "matcher": "flexglue"}),
    "vidmap-romav2": ("vidmap", {**_ONE_VIEW, "matcher": "romav2"}),
    "vidmap-omega-w5-geocalib": ("vidmap", {"calibration": "geocalib", "temporal_smoothing": "on"}),
    "vidmap-omega-w7-ba-only": ("vidmap", {"depth_window": 7, "temporal_smoothing": "ba-only"}),
    "da3-streaming": ("da3", {}),
    "keystone-b-20-da3": ("keystone", {**_NATIVE, "refinement_rounds": 20}),
    "keystone-b-conditioned-da3": ("keystone", {}),
    "keystone-b-da3": ("keystone", _NATIVE),
    "keystone-b-omega": ("keystone-omega", _NATIVE),
    "keystone-gluemap-omega": ("keystone-omega", {"initializer": "gluemap"}),
    "keystone-r-da3": ("keystone", {**_NATIVE, "keystone_matcher": "loma-r"}),
    "keystone-solv3r": ("solv3r-keystone", _NATIVE),
    "omega-from-cameras": ("omega", {}),
    "omega-mac-complete-house": ("continue-omega", {"voxel": _KEYSTONE_VOXEL}),
    "omega-vidmap-5rounds": ("sparse-omega", {"voxel": _KEYSTONE_VOXEL}),
}
for window in (1, 3, 5, 7):
    PRESETS[f"vidmap-omega-w{window}"] = ("vidmap", {"depth_window": window})
for smoothing in ("on", "gp-only", "ba-only"):
    PRESETS[f"vidmap-omega-w5-{smoothing}"] = ("vidmap", {"temporal_smoothing": smoothing})
for model in ("pi3", "pi3x", "vggt_omega"):
    key = "gluemap-" + model.replace("_", "-")
    PRESETS[key] = ("gluemap", {"model": model})
    PRESETS[key + "-comparison"] = ("gluemap-reference", {"model": model})


def preset(value):
    """Recognize removed built-in paths without masking missing user files."""
    path = Path(value).expanduser().resolve()
    if path.suffix == ".json" and path.parent in (CONFIGS, CONFIGS / "experiments"):
        value = path.stem
    return PRESETS.get(value)
