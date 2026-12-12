"""Use the wheel's single LLVM OpenMP runtime, without disabling its safety guard."""
from pathlib import Path
import sys
import sysconfig

if sys.platform == "darwin":
    root = Path(__file__).resolve().parents[1]
    site = Path(sysconfig.get_path("purelib"))
    if not site.is_relative_to(root / ".venv-keystone"):
        raise RuntimeError("Run inside the project-local Keystone environment")
    source = site / "pycolmap/.dylibs/libomp.dylib"
    target = site / "torch/lib/libomp.dylib"
    if not source.is_file() or not target.exists():
        raise RuntimeError("Install the locked runtime before linking OpenMP")
    if not target.is_symlink():
        target.unlink()  # Do not modify a hardlinked UV cache entry.
        target.symlink_to(source)
