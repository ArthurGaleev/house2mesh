#!/bin/sh
export HOUSE2MESH_ROOT="$PWD"
export PYTHONPATH="$HOUSE2MESH_ROOT/vendor/vidmap:$HOUSE2MESH_ROOT/vendor/vidmap/third_party/Depth-Anything-3/src:$HOUSE2MESH_ROOT"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HOME="$HOUSE2MESH_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_XET=1
export HOUSE2MESH_EVO_HOME="$HOUSE2MESH_ROOT/.cache/evo"
export TORCH_HOME="$HOUSE2MESH_ROOT/.cache/torch"
export MPLCONFIGDIR="$HOUSE2MESH_ROOT/.cache/matplotlib"
export UV_CACHE_DIR="$HOUSE2MESH_ROOT/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$HOUSE2MESH_ROOT/.venv-vidmap"
export UV_PYTHON_INSTALL_DIR="$HOUSE2MESH_ROOT/.local/python"
export OMP_NUM_THREADS="${HOUSE2MESH_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${HOUSE2MESH_THREADS:-6}"
export PATH="$HOUSE2MESH_ROOT/.venv-vidmap/bin:$PATH"

. "$HOUSE2MESH_ROOT/scripts/env_models.sh"

# Linux builds of pycolmap can omit Pixi's FAISS, Ceres and other shared libraries
# from the installed module's search path. Keep the caller's CUDA paths intact.
if [ "$(uname -s)" = Linux ]; then
    export HOUSE2MESH_VIDMAP_LIBS="$HOUSE2MESH_ROOT/.local/vidmap/lib:$HOUSE2MESH_ROOT/.pixi/envs/default/lib"
    export LD_LIBRARY_PATH="$HOUSE2MESH_VIDMAP_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
