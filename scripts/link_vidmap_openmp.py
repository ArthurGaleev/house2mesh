"""Use one LLVM OpenMP dylib in this project-local Mac runtime."""
from pathlib import Path
import sys
import sysconfig

if sys.platform == "darwin":
    root = Path(__file__).resolve().parents[1]
    site = Path(sysconfig.get_path("purelib"))
    if not site.is_relative_to(root / ".venv-vidmap"):
        raise RuntimeError("Run only in the project-local VidMap environment")
    source = root / ".pixi/envs/default/lib/libomp.dylib"
    target = site / "torch/lib/libomp.dylib"
    if not source.is_file() or not target.exists():
        raise RuntimeError("Install both locked runtimes before linking OpenMP")
    if not target.is_symlink():
        # Unlink the UV-installed entry; never modify a potentially hardlinked
        # wheel/cache inode, and never disable OpenMP's duplicate-runtime guard.
        target.unlink()
        target.symlink_to(source)
