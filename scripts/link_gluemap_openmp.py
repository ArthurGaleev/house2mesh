"""Use the locked native runtime's OpenMP in this project-local environment."""
from pathlib import Path
import sys
import sysconfig

if sys.platform == 'darwin':
    root = Path(__file__).resolve().parents[1]
    site = Path(sysconfig.get_path('purelib'))
    if not site.is_relative_to(root / '.venv-gluemap'):
        raise RuntimeError('Run inside the GLUEMAP environment')
    source = root / '.pixi/envs/default/lib/libomp.dylib'
    if not source.is_file():
        raise RuntimeError('Install the pinned native dependencies first')
    for name in ('torch/lib', 'faiss/.dylibs', 'sklearn/.dylibs'):
        target = site / name / 'libomp.dylib'
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        if not target.is_file():
            raise RuntimeError('Missing expected OpenMP library: ' + str(target))
        target.unlink()  # Do not modify the UV cache's hardlinked inode.
        target.symlink_to(source)
