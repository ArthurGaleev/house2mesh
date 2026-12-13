#!/bin/sh
# Each runtime sources this file. Remove VidMap's prefix before entering another
# runtime (e.g. DA3 for fusion) or sourcing the VidMap environment again.
if [ -n "${HOUSE2MESH_VIDMAP_LIBS:-}" ]; then
    case "${LD_LIBRARY_PATH:-}" in
        "$HOUSE2MESH_VIDMAP_LIBS") unset LD_LIBRARY_PATH ;;
        "$HOUSE2MESH_VIDMAP_LIBS":*) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH#"$HOUSE2MESH_VIDMAP_LIBS":}" ;;
    esac
    unset HOUSE2MESH_VIDMAP_LIBS
fi

# Called after HOUSE2MESH_ROOT is set. External model storage is explicit.
if [ -n "${HOUSE2MESH_MODELS_DIR:-}" ]; then
    case "$HOUSE2MESH_MODELS_DIR" in
        /*) ;;
        *) HOUSE2MESH_MODELS_DIR="$HOUSE2MESH_ROOT/$HOUSE2MESH_MODELS_DIR" ;;
    esac
    export HOUSE2MESH_MODELS_DIR
    export HF_HOME="$HOUSE2MESH_MODELS_DIR/huggingface"
    export TORCH_HOME="$HOUSE2MESH_MODELS_DIR/torch"
fi
if [ "${HOUSE2MESH_WEIGHTS_OFFLINE:-0}" = 1 ]; then
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
fi
