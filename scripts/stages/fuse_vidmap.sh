#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. ./scripts/env_da3.sh
if [ "$(uname -s)" = Darwin ]; then
    export DYLD_LIBRARY_PATH="$HOUSE2MESH_ROOT/.local/da3-libs"
fi
exec python scripts/stages/fuse_vidmap.py "$@"
