#!/bin/sh
# Install the default pipeline. Native dependencies and Python environments stay local.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) ;;
    Linux-x86_64)
        libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
        if ! printf '%s\n' "$libc" | awk -F '[ .]' '$1 == "glibc" && ($2 > 2 || ($2 == 2 && $3 >= 31)) { ok = 1 } END { exit !ok }'; then
            echo "Open3D requires glibc 2.31 or newer on Linux x86-64. Found: ${libc:-unknown}." >&2
            exit 1
        fi
        ;;
    *) echo 'Setup targets Apple Silicon and Linux x86-64.' >&2; exit 1 ;;
esac
model=${1:-none}
case "$model" in pi3|pi3x|vggt_omega|none) ;; *) echo 'Choose pi3, pi3x, vggt_omega or none.' >&2; exit 1 ;; esac
for command in python3 uv git curl cc c++; do
    command -v "$command" >/dev/null || { echo "Missing user-accessible build tool: $command" >&2; exit 1; }
done
if [ "${HOUSE2MESH_WEIGHTS_OFFLINE:-0}" = 1 ]; then
    python3 -m house2mesh.weights --model "$model"
fi
export UV_LINK_MODE=${UV_LINK_MODE:-copy}
export UV_PYTHON_INSTALL_DIR="$PWD/.local/python"
uv python install --no-bin 3.12
sh scripts/setup_vidmap.sh
(
    . ./scripts/env_vidmap.sh
    python scripts/setup_vidmap_omega.py
)
sh scripts/setup_keystone.sh
if [ "$model" != none ]; then
    sh scripts/setup_gluemap.sh --model "$model"
fi
echo 'Setup finished. Run ./h2m run --help for reconstruction options.'
