.PHONY: check proofs negative metal examples setup frontend scalar offline profiles mask replay model group verify-header benchmark
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -fobjc-arc -framework Foundation -framework Metal
ANTT := .local/antt
RATTLE := .local/rattle
REV := 3237c1496bb7566637d2bacf51c67d8c984d4e56

check: proofs metal frontend scalar profiles mask group generated state-check arm64

profiles:
	python3 -B tests/test_decode_profile.py

proofs:
	$(ANTT) check --no-cache proofs/src

negative:
	@sh tests/reject.sh

metal: .build/check
	.build/check

.build/check: tests/check.mm tests/gpu.h tests/mask_cases.h
	@mkdir -p .build
	xcrun clang++ $(CXXFLAGS) $< -o $@

frontend:
	@sh tests/frontend.sh

scalar: .build/scalar .build/qsa.metal
	.build/scalar .build/qsa.metal

GATES := gdn_activation gate_heads
MIGRATED := top_token cache_rows kv_pack accepted_history select_eight
OPS := top_mask $(MIGRATED)
HEADERS := .build/rattle_state.h $(addprefix .build/,$(addsuffix .h,$(OPS)))
.PHONY: headers
headers: $(HEADERS)

verify-header: headers
	@for file in $(HEADERS); do cmp "$$file" "../Gabbro/src/gabbro/cpp/$${file##*/}" || exit 1; done

replay: verify-header .build/mask.metal
	@sh tests/model.sh

benchmark: verify-header .build/mask.metal
	@sh tests/model.sh --benchmark

model: verify-header .build/mask.metal
	@sh tests/model.sh "$(or $(MODEL),$(error Set MODEL to the Qwen4 model directory))"

mask: .build/mask
	.build/mask .build/mask.metal

group: .build/group .build/top_mask.metal .build/reduce.metal
	PYTHONPATH=compiler python3 -B tests/test_group.py
	.build/group .build/top_mask.metal .build/reduce.metal

.build/group: tests/group.mm tests/gpu.h
	@mkdir -p .build
	xcrun clang++ $(CXXFLAGS) $< -o $@

.PHONY: generated
generated: .build/check .build/operators.metal
	.build/check .build/operators.metal

.build/operators.metal: $(addprefix .build/,$(addsuffix .metal,$(MIGRATED) $(GATES)))
	cat $^ > $@.tmp && mv $@.tmp $@

offline: .build/check .build/operators.metallib .build/group .build/top_mask.metallib .build/reduce.metallib .build/scalar .build/qsa.metallib .build/mask .build/mask.metallib
	.build/check .build/operators.metallib
	.build/scalar .build/qsa.metallib
	.build/mask .build/mask.metallib
	.build/group .build/top_mask.metallib .build/reduce.metallib

.build/mask: tests/mask.mm tests/gpu.h tests/mask_cases.h .build/mask.metal
	xcrun clang++ $(CXXFLAGS) -I.build $< -o $@

.build/qsa.metal: .build/qsa.h tests/scalar.metal
	cat $^ > $@

.build/%.metallib: .build/%.metal
	xcrun -sdk macosx metal -fno-fast-math -c $< -o .build/$*.air
	xcrun -sdk macosx metallib .build/$*.air -o $@

.build/scalar: tests/scalar.mm tests/gpu.h .build/qsa.h
	xcrun clang++ $(CXXFLAGS) -I.build $< -o $@

.PHONY: formal-layers verify-layers
formal-layers: .build/check $(addprefix .build/,$(addsuffix .metal,$(filter-out accepted_history,$(MIGRATED))))
	@sh tests/layers.sh "$(MIR_DIR)"

verify-layers: formal-layers
	@cmp .build/layers/decode.h ../Gabbro/src/gabbro/cpp/rattle/decode.h
	@for name in $(GATES) gdn_gate gdn_update rotate_heads $(basename $(notdir $(wildcard kernels/tiles/*.rt))); do cmp ".build/layers/$$name.h" "../Gabbro/src/gabbro/cpp/$$name.h" || exit 1; done
	@for src in layers/*.rt; do name=$$(basename "$$src" .rt); cmp ".build/layers/$$name.inc" "../Gabbro/src/gabbro/cpp/rattle/$$name.inc" || exit 1; done

COMPILER := compiler/scalar.py compiler/darwin.py compiler/Darwin.antt compiler/src/Lib.antt compiler/antt-project.json $(ANTT)

GROUP := compiler/group.py compiler/tiles.py compiler/packed.py compiler/specialize.py $(COMPILER)
ARM64 := compiler/arm64.py $(GROUP)

.PHONY: antt-host formal-antt
formal-antt: .build/antt-qsa.o
	bash compiler/antt-host.sh "$(ANTT_SHIMS)"
	xcrun clang -arch arm64 -Wall -Wextra -Werror -Iruntime -I.build/antt-formal tests/antt.c $< .build/antt-host/target/release/examples/libformal.a -o .build/antt-formal/probe
	python3 -B tests/verify_facade.py .build/antt-formal/facade.h .build/antt-formal/probe rattle_shim_
	.build/antt-formal/probe .build/antt-formal/cache

antt-host: .build/antt-qsa.o
	bash compiler/antt-host.sh
	xcrun clang -arch arm64 -Wall -Wextra -Werror -Iruntime -I.build/antt-host tests/antt.c $< .build/antt-host/target/release/examples/libbridge.a -o .build/antt-probe
	python3 -B tests/verify_facade.py .build/antt-host/facade.h .build/antt-probe rattle_facade_
	.build/antt-probe .build/antt-host/cache

.build/antt-qsa.o: tests/frontend/qsa.rt $(ARM64)
	python3 -B compiler/arm64.py -c $< -o $@

.PHONY: arm64 formal-arm64 formal-pair state-check
arm64: .build/darwin .build/aggregates
	.build/darwin
	.build/aggregates
	PYTHONPATH=compiler python3 -B tests/test_arm64.py

.build/aggregates.o: tests/frontend/nested.rt tests/frontend/traits.rt $(ARM64)
	python3 -B compiler/arm64.py -c $(filter %.rt,$^) -o $@

.build/aggregates: tests/aggregates.c .build/aggregates.o
	xcrun clang -arch arm64 -Wall -Wextra -Werror $^ -o $@

.build/darwin: tests/darwin.c runtime/darwin.c runtime/darwin.h
	@mkdir -p .build
	xcrun clang -std=c11 -arch arm64 -Wall -Wextra -Werror -O2 -Iruntime tests/darwin.c runtime/darwin.c -o $@

formal-pair:
	@test -n "$(filter %.mir,$(MIR))" && test -f "$(MIR)" || { echo "Set MIR to the pair.mir from rattle mir"; exit 1; }
	python3 -B compiler/arm64.py --entry pair_sum "$(MIR)" -o .build/formal-pair
	test "$$(.build/formal-pair 31 11)" = 42
	test "$$(.build/formal-pair 11 31)" = 11

formal-arm64:
	@test -n "$(filter %.mir,$(MIR))" && test -f "$(MIR)" || { echo "Set MIR to the qsa.mir from rattle mir"; exit 1; }
	python3 -B compiler/arm64.py --entry block_col "$(MIR)" -o .build/formal-qsa
	test "$$(.build/formal-qsa 127 3)" = 511
	test "$$(.build/formal-qsa 0 0)" = 0

state-check: .build/state
	.build/state

.build/arm64-state.o: $(wildcard state/*.rt) $(ARM64)
	python3 -B compiler/arm64.py -c $(filter %.rt,$^) -o $@

.build/state: tests/state.cpp .build/rattle_state.h .build/arm64-state.o
	xcrun clang++ -std=c++20 -O2 -Wall -Wextra -arch arm64 -I.build $< .build/arm64-state.o -o $@

.build/rattle_state.h: $(wildcard state/*.rt) compiler/state.py $(GROUP)
	@mkdir -p .build
	python3 -B compiler/state.py > $@.tmp && mv $@.tmp $@

.build/%.h: kernels/%.rt $(GROUP)
	@mkdir -p .build
	python3 -B compiler/group.py --header $< > $@.tmp && mv $@.tmp $@

.build/%.metal: kernels/%.rt $(GROUP)
	@mkdir -p .build
	python3 -B compiler/group.py $< > $@.tmp && mv $@.tmp $@

.build/mask.metal: tests/frontend/mask.rt compiler/mask.in $(COMPILER)
	@mkdir -p .build
	python3 -B compiler/scalar.py --emit-mask $< > $@.tmp && mv $@.tmp $@

.build/qsa.h: tests/frontend/qsa.rt $(COMPILER)
	@mkdir -p .build
	python3 -B compiler/scalar.py --emit-unchecked $< > $@.tmp && mv $@.tmp $@

examples:
	$(ANTT) check --no-cache $(RATTLE)/antt/lib/native/src/OmegaExamples.antt

BODIES ?= $(wildcard .build/bodies/*)
COMPILER_BODIES ?= $(wildcard .build/compiler-bodies/*)
.PHONY: bootstrap-compiler compare-compiler compiler-objects
bootstrap-compiler: bootstrap-inputs
	python3 -B compiler/stage0.py --compiler

compare-compiler:
	python3 -B tests/compare_mir.py --compiler "$(COMPILER_BODIES)" "$(LINUX_STAGE1)"

compiler-objects:
	python3 -B compiler/library.py "$(BODIES)" --compiler "$(COMPILER_BODIES)"
	xcrun clang -arch arm64 -Wall -Wextra -Werror -Iruntime tests/compiler.c runtime/darwin.c .build/compiler/library.o -o .build/test-compiler
	.build/test-compiler

.PHONY: std-objects compare-std
compare-std:
	python3 -B tests/compare_mir.py "$(BODIES)" "$(LINUX_STAGE1)"

std-objects:
	python3 -B compiler/library.py "$(BODIES)"
	xcrun clang -arch arm64 -Wall -Wextra -Werror -Iruntime tests/library.c runtime/darwin.c .build/library.o -o .build/test-library
	.build/test-library

.PHONY: setup-bootstrap bootstrap-inputs bootstrap-core bootstrap-std bootstrap-bodies
setup-bootstrap: setup
	git -C $(RATTLE) sparse-checkout add antt x86-model rattle/bazel rattle/bootstrap rattle/compiler rattle/library rattle/logic rattle/third_party

bootstrap-inputs:
	@test "$$(git -C $(RATTLE) rev-parse HEAD)" = "$(REV)" && git -C $(RATTLE) diff --exit-code HEAD -- antt rattle x86-model
	bash compiler/inputs.sh

bootstrap-bodies: bootstrap-inputs
	python3 -B compiler/stage0.py --bodies

bootstrap-std: bootstrap-inputs
	python3 -B compiler/stage0.py --std
	xcrun clang -arch arm64 -Wall -Wextra -Werror tests/stdlib.c .build/stdlib.o -o .build/stdlib
	.build/stdlib

bootstrap-core:
	@mkdir -p .build
	python3 -B compiler/stage0.py

setup:
	@if [ ! -d $(RATTLE)/.git ]; then \
		git init -q $(RATTLE) && \
		git -C $(RATTLE) remote add origin https://github.com/anthropics/rattle.git; \
	fi
	@if ! git -C $(RATTLE) rev-parse --verify -q HEAD >/dev/null; then \
		git -C $(RATTLE) fetch --depth=1 --filter=blob:none origin $(REV) && \
		git -C $(RATTLE) sparse-checkout set antt/crates antt/kernels antt/lib antt/third_party antt/tools/agda2antt && \
		git -C $(RATTLE) checkout --detach $(REV); \
	fi
	@test "$$(git -C $(RATTLE) rev-parse HEAD)" = "$(REV)" && git -C $(RATTLE) diff --exit-code HEAD -- antt rattle
	git -C $(RATTLE) sparse-checkout add --stdin < compiler/sources
	@if [ ! -x $(ANTT) ]; then \
		(cd $(RATTLE)/antt && cargo +nightly-2026-08-15 build --locked --target-dir ../../target -p antt) && \
		install -m 755 .local/target/debug/antt $(ANTT); \
	fi
	$(ANTT) check --no-cache proofs/src
