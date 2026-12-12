#!/bin/sh
# Source from the house2mesh root; all downloads and caches remain project-local.
export HOUSE2MESH_ROOT="$PWD"
export HOUSE2MESH_DINOV2="$HOUSE2MESH_ROOT/vendor/dinov2"
export PYTHONPATH="$HOUSE2MESH_ROOT/vendor/Depth-Anything-3/src:$HOUSE2MESH_ROOT/vendor/Depth-Anything-3/da3_streaming:$HOUSE2MESH_ROOT"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HOME="$HOUSE2MESH_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$HOUSE2MESH_ROOT/.cache/torch"
export MPLCONFIGDIR="$HOUSE2MESH_ROOT/.cache/matplotlib"
export NUMBA_CACHE_DIR="$HOUSE2MESH_ROOT/.cache/numba"
export UV_CACHE_DIR="$HOUSE2MESH_ROOT/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$HOUSE2MESH_ROOT/.venv-da3"
export OMP_NUM_THREADS="${HOUSE2MESH_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${HOUSE2MESH_THREADS:-6}"
export PATH="$HOUSE2MESH_ROOT/.venv-da3/bin:$PATH"

. "$HOUSE2MESH_ROOT/scripts/env_models.sh"
