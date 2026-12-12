"""Checked MPS host transfers and retention of native depth confidence."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
vendor = ROOT / "vendor/vidmap"
expected = "b0687390105f8100fe2f853d00b772c7685e9107"
actual = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
if actual != expected:
    raise RuntimeError("Unexpected VidMap source revision: " + actual)


def replace(relative, before, after):
    path = vendor / relative
    source = path.read_text()
    if after in source:
        return
    if before not in source:
        raise RuntimeError("Unexpected source in " + relative)
    path.write_text(source.replace(before, after))


for field in ("matches", "certainty", "covariance"):
    replace("vidmap/frontend/tracking/propagation.py", f"f.{field}.numpy()", f"f.{field}.cpu().numpy()")

# Retain an already-computed output for the same confidence filter in both
# dense variants. No inference, validity, sampled prior, or solver changes.
replace("vidmap/frontend/depth.py",
        '"depth_map": depth_map,\n                        "valid_map": valid_map,\n                        "original_size": original_size,',
        '"depth_map": depth_map,\n                        "valid_map": valid_map,\n                        "conf_map": conf_map,\n                        "original_size": original_size,')
replace("vidmap/frontend/depth.py",
        'image_group.create_dataset("valid", data=valid_map)\n        image_group.attrs["original_width"]',
        'image_group.create_dataset("valid", data=valid_map)\n        if "conf_map" in depth_data:\n            image_group.create_dataset("conf", data=depth_data["conf_map"])\n        image_group.attrs["original_width"]')

# Optional House2Mesh matcher. Upstream's two native matcher paths are unchanged.
replace("vidmap/frontend/options/matching.py",
        '@dataclass(frozen=True, config=ConfigDict(extra="forbid"))\nclass PreprocessingOptions:',
        '@dataclass(frozen=True, config=ConfigDict(extra="forbid"))\nclass RoMaOmegaOptions:\n'
        '    name: Literal["romaomega"] = "romaomega"\n    compile: Literal[False] = False\n'
        '    lc_feature_capacity: int = Field(default=8, ge=2)\n\n\n'
        '@dataclass(frozen=True, config=ConfigDict(extra="forbid"))\nclass PreprocessingOptions:')
replace("vidmap/configuration/config.py",
        'from vidmap.frontend.options.matching import FlexGlueOptions',
        'from vidmap.frontend.options.matching import FlexGlueOptions, RoMaOmegaOptions')
replace("vidmap/configuration/config.py", 'RoMaV2Options | FlexGlueOptions, Field',
        'RoMaV2Options | FlexGlueOptions | RoMaOmegaOptions, Field')
replace("vidmap/frontend/models/tracker.py", 'def tracker_type(conf):\n',
        'def tracker_type(conf):\n    if conf.name == "romaomega":\n'
        '        from house2mesh.vidmap_omega import RoMaOmegaModel\n        return RoMaOmegaModel\n')
