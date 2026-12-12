#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
sh scripts/bootstrap.sh
. ./scripts/env_gluemap.sh
command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 1; }
uv sync --project runtime/gluemap --frozen --python 3.12
python - <<'PY'
import json
from pathlib import Path
import subprocess
for name, source in json.loads(Path('runtime/gluemap/sources.json').read_text()).items():
    if not isinstance(source, dict) or 'revision' not in source:
        continue
    dest = Path('vendor') / name
    if not dest.exists():
        subprocess.run(['git', 'clone', source['url'], str(dest)], check=True)
        subprocess.run(['git', '-C', str(dest), 'checkout', source['revision']], check=True)
    actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != source['revision']:
        raise ValueError('Unexpected source revision: ' + name)
subprocess.run(['git','-C','vendor/gluemap','submodule','update','--init','--recursive'],check=True)
PY
python scripts/patch_gluemap.py
sh scripts/build_gluemap.sh
python scripts/download_gluemap.py "$@"
