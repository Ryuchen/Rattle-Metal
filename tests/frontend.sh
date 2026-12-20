#!/bin/sh
set -eu
mkdir -p .build
.local/antt check --no-cache -j 4 .local/rattle/rattle/reference/src >.build/reference.log 2>&1 || {
    cat .build/reference.log >&2
    exit 1
}
tail -1 .build/reference.log
python3 -B compiler/scalar.py --ir tests/frontend/good.rt > .build/good.ir
grep -Fxq 'scalar-v4 u8;block;set 1 u8_7;set 0 v1;end;return v0' .build/good.ir

sed -e 's/while i < 512/while i < 2/' -e 's/col += 256/col += 128/' \
    -e 's/stride: u32, mask: \&mut \[u8\]/mask: \&mut [u8], stride: u32/' \
    tests/frontend/mask.rt > .build/pair.rt
python3 -B compiler/scalar.py --emit-mask .build/pair.rt > .build/pair.metal
xcrun clang++ -std=c++20 -I.build -x c++ - -o .build/pair <<'CPP'
#include "pair.metal"
int main() {
    static_assert(MaskLayout::threads == 128);
    if (MaskLayout::bind(0, 1, 2, 3, 4) != std::vector<int>{1, 0, 3, 2, 4}) return 1;
    unsigned blocks[1024] = {9, 0, 3, 0, 7};
    return any_block(4096, 12, blocks, 2) && !any_block(4096, 28, blocks, 2) ? 0 : 1;
}
CPP
.build/pair
echo 'PASS generated scan bound, threadgroup width and reordered slots'
