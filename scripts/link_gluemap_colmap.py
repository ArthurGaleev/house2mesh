"""Share pinned CPU COLMAP/Ceres libraries; avoid conflicting wheel copies."""
from pathlib import Path
import sysconfig

root = Path(__file__).resolve().parents[1]
site = Path(sysconfig.get_path('purelib'))
if not site.is_relative_to(root / '.venv-gluemap'):
    raise RuntimeError('Run inside the GLUEMAP environment')
source = root / '.pixi/envs/default/lib/python3.12/site-packages/pycolmap'
target = site / 'pycolmap'
if not source.is_dir():
    raise RuntimeError('Install pixi.lock native dependencies first')
if target.is_symlink() and target.resolve() == source.resolve():
    pass
elif target.exists() or target.is_symlink():
    raise RuntimeError('Unexpected installed COLMAP; sync the GLUEMAP environment first')
else:
    target.symlink_to(source, target_is_directory=True)
