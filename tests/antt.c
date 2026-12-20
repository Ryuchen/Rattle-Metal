#include "antt.h"
#include <assert.h>
#include <stdio.h>

extern uint32_t rattle_block_col(uint32_t block, uint32_t lane);

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *prelude =
        "pub from Prim.Native.Nat use ℕ, suc\n"
        "pub data List (A : Type 0) : Type 0 where\n"
        "  end : List A\n"
        "  more : A → List A → List A\n"
        "pub data Option (A : Type 0) : Type 0 where\n"
        "  none : Option A\n"
        "  some : A → Option A\n";
    uint8_t bytes[] = {9, 9};
    const char *expr = "some (more (suc 126) (more 3 end))";
    assert(rattle_antt_compute(argv[1], prelude, expr, bytes, 1) == 2);
    assert(bytes[0] == 9 && bytes[1] == 9);
    assert(rattle_antt_compute(argv[1], prelude, expr, bytes, sizeof bytes) == 2);
    assert(bytes[0] == 127 && bytes[1] == 3);
    assert(rattle_block_col(bytes[0], bytes[1]) == 511);
    puts("PASS AnTT facade to ARM64 block_col");
}
