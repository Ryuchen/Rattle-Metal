#!/bin/sh
set -eu
mkdir -p .build
.local/antt check --no-cache -j 4 .local/rattle/rattle/reference/src >.build/reference.log 2>&1 || {
    cat .build/reference.log >&2
    exit 1
}
tail -1 .build/reference.log
python3 compiler/scalar.py --ir tests/frontend/good.rt > .build/good.ir
grep -Fxq 'scalar-v3 u8;block;set 1 u8_7;set 0 v1;end;return v0' .build/good.ir

sed 's/while i < 512/while i < 2/' tests/frontend/mask.rt > .build/pair.rt
python3 compiler/scalar.py --emit-mask .build/pair.rt > .build/pair.metal
xcrun clang++ -std=c++20 -I.build -x c++ - -o .build/pair <<'CPP'
#include "pair.metal"
int main() {
    unsigned blocks[512] = {9, 3, 7};
    return any_block(4096, 12, blocks) && !any_block(4096, 28, blocks) ? 0 : 1;
}
CPP
.build/pair
echo 'PASS ARM64 scan uses the loop bound from Rattle'
