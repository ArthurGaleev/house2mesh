#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
out=${1:-output/cuda-preflight}
model=${2:-none}
case "$model" in pi3|pi3x|vggt_omega|none) ;; *) echo 'Unknown model profile' >&2; exit 1 ;; esac
case "${CUDA_VISIBLE_DEVICES:-}" in
    ''|*,*|-1) echo 'Export CUDA_VISIBLE_DEVICES with the UUID of your allocated GPU first.' >&2; exit 1 ;;
esac
export HOUSE2MESH_WEIGHTS_OFFLINE=1
python3 -m house2mesh.weights --model "$model"
for runtime in vidmap keystone da3 gluemap; do
    if [ "$runtime" = gluemap ] && [ "$model" = none ]; then continue; fi
    (
        . "./scripts/env_$runtime.sh"
        python scripts/checks/check_server_runtime.py --runtime "$runtime" --out "$out/$runtime"
    )
done
echo 'Runtime checks passed. Next: a small complete photo reconstruction and its manual resume.'
