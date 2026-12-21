#!/bin/sh
set -eu
mir=${1:?Set MIR_DIR to the output directory of compiler/export-layers.sh}
out=.build/layers
mkdir -p "$out"
engine=../Gabbro/engine
python3 -B compiler/layers.py "$engine" "$mir" "$out/generated"
for src in "$engine"/layers/*.rt state/checkpoint.rt; do
    name=$(basename "$src" .rt)
    python3 -B compiler/arm64.py -c --bindings "$src" "$mir/$name.mir" -o "$out/$name.o"
done
for src in "$engine"/kernels/tiles/*.rt "$engine"/kernels/*.rt kernels/accepted_history.rt kernels/gate_heads.rt kernels/gdn_activation.rt; do
    name=$(basename "$src" .rt)
    python3 -B compiler/group.py --mir "$mir/$name.mir" "$src" > "$out/$name.metal"
done
xcrun clang++ -std=c++20 -arch arm64 -Wall -Wextra -Werror tests/layers.cpp "$out/layer.o" "$out/gdn.o" "$out/attention.o" \
    "$out/layout.o" "$out/stack.o" "$out/restore.o" "$out/mix_layout.o" "$out/gemm_layout.o" \
    "$out/draft.o" "$out/graph_action.o" "$out/partitions.o" "$out/verification_depth.o" \
    "$out/sample_token.o" "$out/sample_adjust.o" "$out/sample_mass.o" "$out/confirm_token.o" "$out/generation_window.o" "$out/graph_slot.o" \
    "$out/prefill.o" "$out/checkpoint.o" "$out/proposal_window.o" "$out/draft_chain.o" \
    "$out/graph_slots.o" "$out/graph_fence.o" "$out/graph_unpack.o" "$out/model_pass.o" \
    "$out/router_layout.o" "$out/attention_dispatch.o" "$out/decode_round.o" "$out/dmtp_route.o" \
    "$out/dense_parts.o" "$out/decode_window.o" "$out/ane_shared_tiles.o" -o "$out/dispatch"
"$out/dispatch"
cat "$out/gdn_gate.metal" "$out/gdn_update.metal" "$out/rotate_heads.metal" \
    "$out/gate_heads.metal" "$out/gdn_activation.metal" "$out/accepted_history.metal" \
    .build/top_token.metal .build/cache_rows.metal .build/kv_pack.metal .build/select_eight.metal \
    tests/tiles.metal "$out/quant_tile.metal" "$out/prompt_matrix.metal" \
    "$out/prompt_delta.metal" "$out/sparse_tiles.metal" > "$out/operators.metal"
xcrun -sdk macosx metal -fno-fast-math -c "$out/operators.metal" -o "$out/operators.air"
xcrun -sdk macosx metallib "$out/operators.air" -o "$out/operators.metallib"
.build/check --layers "$out/operators.metal" "$out/operators.metallib"
