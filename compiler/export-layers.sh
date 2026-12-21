#!/bin/sh
set -eu
root=${1:?Pass the upstream rattle directory with a Stage 5 build}
out=${2:?Pass the output directory}
engine=${3:-../Gabbro/engine}
mkdir -p "$out"
tmp=$(mktemp -d "$out/.export.XXXXXXXX")
remote=
cleanup() {
    case "$remote" in /tmp/rattle.????????) docker exec "$RATTLE_CONTAINER" rm -rf -- "$remote";; esac
    rm -rf "$tmp"
}
trap cleanup EXIT
for src in "$engine"/constants.rt "$engine"/dispatch.rt "$engine"/layers/*.rt "$engine"/kernels/*.rt "$engine"/kernels/tiles/*.rt "$engine"/kernels/tiles/helpers/*.rt "$engine"/kernels/decode/*.rt state/*.rt kernels/accepted_history.rt kernels/gate_heads.rt kernels/gdn_activation.rt; do
    name=$(basename "$src")
    if [ -e "$tmp/$name" ]; then echo "Duplicate source $name" >&2; exit 1; fi
    cp "$src" "$tmp/$name"
done
compile='
set -eu
for src in "$2"/*.rt; do
    "$1/build/rattle" mir --library-crates core,os,access,heap,global,alloc,std \
        --crate-name layer --interface "$1/build/stage5/core.interface" \
        --output "${src%.rt}.mir" "$src"
done'
if [ -n "${RATTLE_CONTAINER:-}" ]; then
    remote=$(docker exec "$RATTLE_CONTAINER" mktemp -d /tmp/rattle.XXXXXXXX)
    docker cp "$tmp/." "$RATTLE_CONTAINER:$remote/"
    docker exec "$RATTLE_CONTAINER" sh -c "$compile" sh "$root" "$remote"
    docker cp "$RATTLE_CONTAINER:$remote/." "$tmp/"
else
    sh -c "$compile" sh "$root" "$tmp"
fi
mv "$tmp"/*.rt "$tmp"/*.mir "$out/"
