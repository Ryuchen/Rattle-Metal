#!/bin/sh
set -eu
mir=${1:?Set MIR_DIR to the output directory of compiler/export-layers.sh}
out=.build/layers
mkdir -p "$out"
for src in layers/*.rt kernels/tiles/*.rt kernels/gate_heads.rt kernels/gdn_activation.rt kernels/accepted_history.rt kernels/gdn_gate.rt kernels/gdn_update.rt kernels/rotate_heads.rt; do
    name=$(basename "$src" .rt)
    cmp "$src" "$mir/$name.rt"
    case "$src" in
        layers/*)
            python3 -B compiler/layers.py "$src" "$mir/$name.mir" > "$out/$name.inc"
            python3 -B compiler/arm64.py -c --bindings "$src" "$mir/$name.mir" -o "$out/$name.o"
            ;;
        kernels/*)
            python3 -B compiler/group.py --mir "$mir/$name.mir" "$src" > "$out/$name.metal"
            python3 -B compiler/group.py --mir "$mir/$name.mir" --header "$src" > "$out/$name.h"
            ;;
    esac
done
python3 -B compiler/fragments.py "$mir" > "$out/decode.h"
python3 -B compiler/arm64.py -c state/checkpoint.rt -o "$out/checkpoint.o"
xcrun clang++ -std=c++20 -arch arm64 -Wall -Wextra -Werror tests/layers.cpp "$out/layer.o" "$out/gdn.o" "$out/attention.o" \
    "$out/layout.o" "$out/stack.o" "$out/restore.o" "$out/mix_layout.o" "$out/gemm_layout.o" \
    "$out/draft.o" "$out/graph_action.o" "$out/partitions.o" "$out/verification_depth.o" \
    "$out/sample_token.o" "$out/confirm_token.o" "$out/generation_window.o" "$out/graph_slot.o" \
    "$out/prefill.o" "$out/checkpoint.o" "$out/proposal_window.o" "$out/draft_chain.o" \
    "$out/graph_slots.o" "$out/graph_fence.o" "$out/graph_unpack.o" "$out/model_pass.o" \
    "$out/router_layout.o" "$out/attention_dispatch.o" "$out/decode_round.o" -o "$out/dispatch"
"$out/dispatch"
cat "$out/gdn_gate.metal" "$out/gdn_update.metal" "$out/rotate_heads.metal" \
    "$out/gate_heads.metal" "$out/gdn_activation.metal" "$out/accepted_history.metal" \
    .build/top_token.metal .build/cache_rows.metal .build/kv_pack.metal .build/select_eight.metal \
    tests/tiles.metal "$out/quant_tile.metal" "$out/prompt_matrix.metal" \
    "$out/prompt_delta.metal" "$out/sparse_tiles.metal" > "$out/operators.metal"
xcrun -sdk macosx metal -fno-fast-math -c "$out/operators.metal" -o "$out/operators.air"
xcrun -sdk macosx metallib "$out/operators.air" -o "$out/operators.metallib"
.build/check --layers "$out/operators.metal" "$out/operators.metallib"
