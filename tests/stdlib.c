#include <assert.h>
#include <stdint.h>
#include <stdio.h>

extern uintptr_t rattle_one_fewer(uintptr_t len);

int main(void) {
    assert(rattle_one_fewer(0) == 0);
    assert(rattle_one_fewer(1) == 0);
    assert(rattle_one_fewer(UINTPTR_MAX) == UINTPTR_MAX - 1);
    puts("PASS std::collections::btree_map::raw::one_fewer on Darwin");
}
