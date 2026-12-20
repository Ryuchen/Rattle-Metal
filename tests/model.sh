#!/bin/sh
set -eu
g=../Gabbro
dir=$g/.dev/cpp
tmp=$(mktemp -d "$PWD/.build/model.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cp -R "$g/src/gabbro/cpp" "$tmp/cpp"
sed -i '' '/static auto mask=qsa_library().pipeline("causal_mask");/a\
    original_mask = mask.get();
    /static auto choose=qsa_library().pipeline("choose_blocks"),sort=/a\
    original_pick = choose.get();
' "$tmp/cpp/qsa.h"
sed -i '' '/return native::sparse_mask(score,A(offset),len);/i\
        if (original) return native::block_mask(native::top_blocks(score,offset,false),offset);
' "$tmp/cpp/model.h"
sed -i '' '/encoder.set_compute_pipeline_state(step.kernel.get());/i\
            record_pipeline(step.kernel.get());
' "$tmp/cpp/metal_plan.h"
cp "$dir"/gabbro_*.metallib "$tmp/"
/usr/bin/clang++ -O2 -std=c++20 -arch arm64 -mcpu=apple-m1 -D_METAL_ -DACCELERATE_NEW_LAPACK \
    -isystem "$dir/json-c/include" -isystem "$dir/include" -isystem "$dir/include/metal_cpp" \
    -I"$tmp/cpp" -Iintegration -I.build -I"$g/kernels/include" -I"$g/kernels/attention/csrc" -I"$g/kernels/quant_matmul/csrc" \
    "$tmp/cpp/metal_runtime.cpp" "$tmp/cpp/rattle/plans.s" tests/model.cpp "$g/kernels/quant_matmul/csrc/ane/ane_hybrid.mm" \
    -Wl,-dead_strip -framework Accelerate -framework Foundation -framework Metal -framework IOKit \
    -framework IOSurface "$dir/json-c/lib/libjson-c.a" -o "$tmp/model"
"$tmp/model" .build/mask.metal "$@"
