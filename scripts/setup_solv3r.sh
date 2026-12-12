#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
. ./scripts/env_keystone.sh
python - <<'PY'
import json, subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download
from house2mesh.inputs import sha256
pins = json.loads(Path('runtime/solv3r/sources.json').read_text())
source, weight = pins['solv3r'], pins['weights']
dest = Path('vendor/solv3r')
if not dest.exists():
    subprocess.run(['git', 'clone', source['url'], str(dest)], check=True)
    subprocess.run(['git', '-C', str(dest), 'checkout', source['revision']], check=True)
assert subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip() == source['revision']
assert not subprocess.check_output(['git', '-C', str(dest), 'diff', 'HEAD', '--'])
path = Path(hf_hub_download(weight['repo'], weight['filename'], revision=weight['revision'], token=False))
assert sha256(path) == weight['sha256'], 'Solv3R weight checksum mismatch'
print('Verified pinned Solv3R source and weights; uses the existing Keystone runtime lock.')
PY
