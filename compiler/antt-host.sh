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
name=bridge
directory=.build/antt-host
if [[ $# -eq 1 ]]; then
    name=formal
    directory=.build/antt-formal
    mkdir -p "$directory"
    if ! cmp -s "$1" "$directory/shims.rs"; then
        cp "$1" "$directory/shims.rs"
    fi
fi
mkdir -p "$directory"
cd "$directory"
ln -sfn "$upstream/antt" antt
ln -sfn "$upstream/rattle/compiler/antt-facade" facade
ln -sfn "$root/runtime/antt.rs" bridge.rs
ln -sfn "$upstream/rattle/compiler/antt/src/facade.rt" facade.rt
python3 -B "$root/compiler/facade.py" "$name"
cp antt/Cargo.lock Cargo.lock
awk -v example="$name" '
    /^\[\[bin\]\]/ {print "[[example]]"; print "name = \"" example "\""; print "path = \"" example ".rs\""; print "crate-type = [\"staticlib\"]"; skip = 1}
    /^\[dependencies\]/ {skip = 0}
    !skip
' "$upstream/rattle/bootstrap/image/Cargo.toml" > Cargo.toml
cargo +nightly-2026-08-15 build --release --target-dir "$root/.build/antt-host/target" --example "$name"
