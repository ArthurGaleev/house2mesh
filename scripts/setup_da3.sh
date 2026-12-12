#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
. ./scripts/env_da3.sh
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/ first.' >&2; exit 1; }
export UV_PYTHON_INSTALL_DIR="$HOUSE2MESH_ROOT/.local/python"
if [ ! -d vendor/Depth-Anything-3 ]; then
    git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git vendor/Depth-Anything-3
    git -C vendor/Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
fi
git -C vendor/Depth-Anything-3 submodule update --init --recursive
if [ ! -d vendor/dinov2 ]; then
    git clone https://github.com/facebookresearch/dinov2.git vendor/dinov2
    git -C vendor/dinov2 checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
fi
uv sync --project runtime/da3 --frozen --python 3.12
python scripts/patch_da3.py
python scripts/download_da3.py
# The macOS Open3D wheel needs libusb, supplied by the locked native environment.
if [ "$(uname -s)" = Darwin ]; then
    ./scripts/bootstrap.sh
    mkdir -p .local/da3-libs
    cp -p .pixi/envs/default/lib/libusb-1.0.0.dylib .local/da3-libs/libusb-1.0.0.dylib
fi
