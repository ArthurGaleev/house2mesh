#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
. ./scripts/env_keystone.sh
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/ first.' >&2; exit 1; }
uv sync --project runtime/keystone --frozen --python 3.12
python scripts/link_keystone_openmp.py
python - <<'PY'
import json, subprocess
from pathlib import Path
for name, source in json.loads(Path('runtime/keystone/sources.json').read_text()).items():
    if not isinstance(source, dict) or 'url' not in source:
        continue
    dest = Path('vendor') / name
    if not dest.exists():
        subprocess.run(['git', 'clone', source['url'], str(dest)], check=True)
        subprocess.run(['git', '-C', str(dest), 'checkout', source['revision']], check=True)
    actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != source['revision']:
        raise ValueError(f'Unexpected {name} source: {actual}')
PY
python scripts/patch_keystone.py
python scripts/download_keystone.py
python -c 'import torch, pycolmap, poselib; print("Keystone runtime:", torch.__version__, pycolmap.__version__, poselib.__version__)'
