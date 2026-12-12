#!/bin/sh
# Source from the project root. Keep dependencies, models and caches local.
export HOUSE2MESH_ROOT="$PWD"
export PYTHONPATH="$HOUSE2MESH_ROOT/vendor/keystone:$HOUSE2MESH_ROOT/vendor/loma/src:$HOUSE2MESH_ROOT/vendor/megaloc:$HOUSE2MESH_ROOT"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HOME="$HOUSE2MESH_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_XET=1
export TORCH_HOME="$HOUSE2MESH_ROOT/.cache/torch"
export UV_CACHE_DIR="$HOUSE2MESH_ROOT/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$HOUSE2MESH_ROOT/.venv-keystone"
export UV_PYTHON_INSTALL_DIR="$HOUSE2MESH_ROOT/.local/python"
export OMP_NUM_THREADS="${HOUSE2MESH_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${HOUSE2MESH_THREADS:-6}"
export PATH="$HOUSE2MESH_ROOT/.venv-keystone/bin:$PATH"

. "$HOUSE2MESH_ROOT/scripts/env_models.sh"
