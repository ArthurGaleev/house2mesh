#!/bin/sh
# Each stage runs in its own pinned environment. The workflow passes arguments verbatim.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
stage=${1:-}
case "$stage" in
    vidmap|keystone|gluemap|da3|imloc) env_name=$stage; module=$stage ;;
    continue-omega) env_name=vidmap; module=omega_continue ;;
    classical)
        shift
        export HOUSE2MESH_ROOT="$PWD"
        . ./scripts/env.sh
        ./scripts/bootstrap.sh
        exec .pixi/envs/default/bin/python scripts/stages/run_reconstruction.py "$@"
        ;;
    *)
        echo 'Usage: scripts/stage.sh {vidmap|keystone|imloc|da3|gluemap|classical|continue-omega} [args...]' >&2
        exit 2
        ;;
esac
shift
. "./scripts/env_$env_name.sh"
python="$UV_PROJECT_ENVIRONMENT/bin/python"
if [ "$stage" = da3 ]; then
    models_root=${HOUSE2MESH_MODELS_DIR:-"$PWD/models"}
    if [ ! -x "$python" ] || [ ! -f "$models_root/da3-streaming/identity.json" ]; then
        ./scripts/setup_da3.sh
    fi
fi
if [ ! -x "$python" ]; then
    echo "Missing $env_name environment. Run ./h2m setup or see configs/README.md for optional methods." >&2
    exit 1
fi
exec "$python" -m "house2mesh.$module" "$@"
