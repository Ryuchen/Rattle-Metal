#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Adapted from lay_out_image in Rattle's bootstrap/steps.sh.
set -euo pipefail
root=$PWD
upstream=$root/.local/rattle
if [[ -x .local/cargo/bin/cargo ]]; then
    export PATH="$root/.local/cargo/bin:$PATH"
    export RUSTUP_HOME="$root/.local/rustup" CARGO_HOME="$root/.local/cargo"
fi
mkdir -p .build/antt-host
cd .build/antt-host
ln -sfn "$upstream/antt" antt
ln -sfn "$upstream/rattle/compiler/antt-facade" facade
ln -sfn "$root/runtime/antt.rs" bridge.rs
ln -sfn "$upstream/rattle/compiler/antt/src/facade.rt" facade.rt
python3 -B "$root/compiler/facade.py"
cp antt/Cargo.lock Cargo.lock
awk '
    /^\[\[bin\]\]/ {print "[[example]]"; print "name = \"bridge\""; print "path = \"bridge.rs\""; print "crate-type = [\"staticlib\"]"; skip = 1}
    /^\[dependencies\]/ {skip = 0}
    !skip
' "$upstream/rattle/bootstrap/image/Cargo.toml" > Cargo.toml
cargo +nightly-2026-08-15 build --release --example bridge
