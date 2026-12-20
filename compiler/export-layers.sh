#!/bin/sh
set -eu
root=${1:?Pass the upstream rattle directory with a Stage 5 build}
out=${2:?Pass the output directory}
mkdir -p "$out"
for src in layers/*.rt kernels/tiles/*.rt kernels/decode/*.rt kernels/gate_heads.rt kernels/gdn_activation.rt kernels/accepted_history.rt kernels/gdn_gate.rt kernels/gdn_update.rt kernels/rotate_heads.rt; do
    name=$(basename "$src" .rt)
    "$root/build/rattle" mir --library-crates core,os,access,heap,global,alloc,std \
        --crate-name layer --interface "$root/build/stage5/core.interface" \
        --output "$out/$name.mir" "$src"
    cp "$src" "$out/$name.rt"
done
