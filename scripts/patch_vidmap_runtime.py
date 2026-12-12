"""Keep third-party runtime side effects inside the project."""
import os
from pathlib import Path
import sysconfig

root = Path(__file__).resolve().parents[1]
site = Path(sysconfig.get_path("purelib"))
if not site.is_relative_to(root / ".venv-vidmap"):
    raise RuntimeError("Run only in the VidMap runtime")
target = site / "evo/tools/settings.py"
before = 'USER_ASSETS_PATH = Path.home() / ".evo"'
after = 'USER_ASSETS_PATH = Path(__import__("os").environ["HOUSE2MESH_EVO_HOME"])'
source = target.read_text()
if before in source:
    pending = target.with_suffix(".patched")
    pending.write_text(source.replace(before, after))
    os.replace(pending, target)
elif after not in source:
    raise RuntimeError("Unexpected evo settings source")
