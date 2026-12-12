#!/bin/sh
# Project-local tools/cache for the retained classical baseline.
if [ -z "${HOUSE2MESH_ROOT:-}" ]; then
    HOUSE2MESH_ROOT=$(pwd -P)
fi
if [ ! -f "$HOUSE2MESH_ROOT/pixi.toml" ]; then
    echo 'Run from the house2mesh workspace root.' >&2
    return 1
fi
export HOUSE2MESH_ROOT
export PIXI_HOME="$HOUSE2MESH_ROOT/.local/pixi"
export PIXI_CACHE_DIR="$HOUSE2MESH_ROOT/.cache/pixi"
export RATTLER_CACHE_DIR="$PIXI_CACHE_DIR"
export TMPDIR="$HOUSE2MESH_ROOT/.work/tmp"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="$HOUSE2MESH_ROOT/.local/bin:$HOUSE2MESH_ROOT/.pixi/envs/default/bin:$PATH"
mkdir -p "$TMPDIR" "$HOUSE2MESH_ROOT/.local/bin" "$PIXI_HOME" "$PIXI_CACHE_DIR"
