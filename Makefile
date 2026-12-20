.PHONY: check proofs negative metal examples setup frontend scalar offline profiles mask replay model group verify-header benchmark
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -fobjc-arc -framework Foundation -framework Metal
ANTT := .local/antt
RATTLE := .local/rattle
REV := 3237c1496bb7566637d2bacf51c67d8c984d4e56

check: proofs metal frontend scalar profiles mask group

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

verify-header: .build/top_mask.h
	cmp $< ../Gabbro/src/gabbro/cpp/top_mask.h

replay: verify-header .build/mask.metal
	@sh tests/model.sh

benchmark: verify-header .build/mask.metal
	@sh tests/model.sh --benchmark

model: verify-header .build/mask.metal
	@sh tests/model.sh "$(or $(MODEL),$(error Set MODEL to the Qwen4 model directory))"

mask: .build/mask
	.build/mask .build/mask.metal

group: .build/group .build/top_mask.metal .build/reduce.metal
	.build/group .build/top_mask.metal .build/reduce.metal

.build/group: tests/group.mm tests/gpu.h
	@mkdir -p .build
	xcrun clang++ $(CXXFLAGS) $< -o $@

offline: .build/group .build/top_mask.metallib .build/reduce.metallib .build/scalar .build/qsa.metallib .build/mask .build/mask.metallib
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

COMPILER := compiler/scalar.py compiler/src/Lib.antt compiler/antt-project.json $(ANTT)

.build/top_mask.h: kernels/top_mask.rt compiler/group.py $(COMPILER)
	@mkdir -p .build
	python3 -B compiler/group.py --header $< > $@.tmp && mv $@.tmp $@

.build/%.metal: kernels/%.rt compiler/group.py $(COMPILER)
	@mkdir -p .build
	python3 -B compiler/group.py $< > $@.tmp && mv $@.tmp $@

.build/mask.metal: tests/frontend/mask.rt compiler/mask.in $(COMPILER)
	@mkdir -p .build
	python3 compiler/scalar.py --emit-mask $< > $@.tmp && mv $@.tmp $@

.build/qsa.h: tests/frontend/qsa.rt $(COMPILER)
	@mkdir -p .build
	python3 compiler/scalar.py --emit-unchecked $< > $@.tmp && mv $@.tmp $@

examples:
	$(ANTT) check --no-cache $(RATTLE)/antt/lib/native/src/OmegaExamples.antt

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
