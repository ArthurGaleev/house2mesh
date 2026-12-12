#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
# Installs the locked CPU libraries and the separate dense-depth/fusion runtime.
sh scripts/bootstrap.sh
sh scripts/setup_da3.sh
. ./scripts/env_vidmap.sh
uv sync --project runtime/vidmap --frozen --python 3.12
python - <<'PY'
import json
from pathlib import Path
import subprocess
sources = json.loads(Path('runtime/vidmap/sources.json').read_text())
for name, source in sources.items():
    if not isinstance(source, dict) or 'revision' not in source:
        continue
    dest = Path('vendor') / name
    if not dest.exists():
        subprocess.run(['git', 'clone', source['url'], str(dest)], check=True)
        subprocess.run(['git', '-C', str(dest), 'checkout', source['revision']], check=True)
    actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != source['revision']:
        raise RuntimeError(f'Unexpected {name} source revision: {actual}')
subprocess.run(['git', '-C', 'vendor/vidmap', 'submodule', 'update', '--init', '--recursive'], check=True)
subprocess.run(['git', '-C', 'vendor/poselib-vidmap', 'submodule', 'update', '--init', 'pybind/pybind11'], check=True)
PY
python scripts/link_vidmap_openmp.py
python scripts/patch_vidmap_runtime.py
python scripts/patch_vidmap.py
sh scripts/build_vidmap.sh
python scripts/download_vidmap.py
python -c 'import torch, pycolmap, pyceres, poselib, vidmap_native; print("Native runtime:", torch.__version__, pycolmap.__version__)'
