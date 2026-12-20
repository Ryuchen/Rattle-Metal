.PHONY: check proofs negative metal examples setup
ANTT := .local/antt
RATTLE := .local/rattle
REV := 3237c1496bb7566637d2bacf51c67d8c984d4e56

check: proofs negative metal examples

proofs:
	$(ANTT) check --no-cache proofs/src

negative:
	@sh tests/reject.sh

metal: .build/check
	.build/check

.build/check: tests/check.mm
	@mkdir -p .build
	xcrun clang++ -std=c++20 -O2 -Wall -Wextra -fobjc-arc -framework Foundation -framework Metal $< -o $@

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
	@test "$$(git -C $(RATTLE) rev-parse HEAD)" = "$(REV)" && git -C $(RATTLE) diff --exit-code HEAD -- antt
	@if [ ! -x $(ANTT) ]; then \
		(cd $(RATTLE)/antt && cargo +nightly-2026-08-15 build --locked --target-dir ../../target -p antt) && \
		install -m 755 .local/target/debug/antt $(ANTT); \
	fi
	$(ANTT) check --no-cache proofs/src
