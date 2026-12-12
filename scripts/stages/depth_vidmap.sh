#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
. ./scripts/env_da3.sh
exec python scripts/stages/depth_vidmap.py "$@"
