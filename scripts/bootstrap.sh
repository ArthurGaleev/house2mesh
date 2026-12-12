#!/bin/sh
set -eu
HOUSE2MESH_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$HOUSE2MESH_ROOT"
. ./scripts/env.sh
version=0.75.0
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) platform=aarch64-apple-darwin ;;
    Linux-x86_64) platform=x86_64-unknown-linux-musl ;;
    *) echo 'The provided Pixi manifest targets Apple Silicon and x86-64 Linux.' >&2; exit 1 ;;
esac
bin="$HOUSE2MESH_ROOT/.local/bin/pixi"
if [ ! -x "$bin" ]; then
    asset="pixi-$platform"
    url="https://github.com/prefix-dev/pixi/releases/download/v$version/$asset"
    temp=$(mktemp -d "$TMPDIR/bootstrap.XXXXXXXX")
    trap 'rm -f "$temp/pixi" "$temp/expected" && rmdir "$temp"' EXIT
    if [ "$platform" = aarch64-apple-darwin ]; then
        expected=4c1683c64ef1ed2b36b210310bd0dcff4460b3fb74b59ddca3407c2943d4de15
    else
        curl -fsSL --retry 2 "https://api.github.com/repos/prefix-dev/pixi/releases/tags/v$version" -o "$temp/expected"
        expected=$(python3 -c 'import json,sys; a=next(x for x in json.load(open(sys.argv[1]))["assets"] if x["name"]==sys.argv[2]); print(a["digest"].split(":")[1])' "$temp/expected" "$asset")
    fi
    curl -fsSL --retry 2 "$url" -o "$temp/pixi"
    python3 -c 'import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); sys.exit(0 if h==sys.argv[2] else "Pixi checksum mismatch")' "$temp/pixi" "$expected"
    chmod 755 "$temp/pixi"
    mv "$temp/pixi" "$bin"
fi
if [ "${1:-}" = "--lock-only" ]; then
    "$bin" lock
elif [ -f pixi.lock ]; then
    "$bin" install --locked
else
    "$bin" lock
    "$bin" install --locked
fi
