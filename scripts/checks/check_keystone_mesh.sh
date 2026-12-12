#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. ./scripts/env_da3.sh
exec python scripts/checks/check_keystone_mesh.py "$@"
