#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

extern uintptr_t rattle_one_fewer(uintptr_t);
extern uintptr_t rattle_alignment(uintptr_t, uintptr_t);
extern bool rattle_has_shortcut(uintptr_t, uintptr_t);
extern uintptr_t rattle_rounded(uintptr_t, uintptr_t);
extern bool rattle_should_join(uintptr_t, uintptr_t);
extern uintptr_t rattle_room_in(uintptr_t);
extern uintptr_t rattle_size_for(uintptr_t);
extern uintptr_t rattle_usable(uintptr_t);
extern bool rattle_is_worth_marking(uintptr_t, uintptr_t);

int main(void) {
    assert(rattle_one_fewer(0) == 0);
    assert(rattle_one_fewer(1) == 0);
    assert(rattle_one_fewer(UINTPTR_MAX) == UINTPTR_MAX - 1);
    assert(rattle_alignment(8, 16) == 16);
    assert(rattle_alignment(32, 1) == 32);
    assert(rattle_has_shortcut(1, 256));
    assert(!rattle_has_shortcut(1, 257));
    assert(!rattle_has_shortcut(8, 8));
    assert(!rattle_has_shortcut(8, 0));
    assert(rattle_rounded(17, 8) == 24);
    assert(rattle_rounded(16, 8) == 16);
    assert(rattle_should_join(63, 9));
    assert(!rattle_should_join(63, 8));
    assert(rattle_should_join(62, 8));
    assert(!rattle_should_join(62, 1));
    assert(rattle_room_in(16) == 16);
    assert(rattle_room_in(32) == 28);
    assert(rattle_room_in(UINTPTR_MAX) == UINTPTR_MAX - (UINTPTR_MAX >> 3));
    assert(rattle_size_for(7) == 24);
    assert(rattle_size_for(31) == 59);
    assert(rattle_usable(1023) == 1023);
    assert(rattle_usable(UINTPTR_MAX) == 1024);
    assert(rattle_is_worth_marking(14, 16));
    assert(!rattle_is_worth_marking(15, 16));
    puts("PASS Darwin std B-tree, hash table, vectored I/O and heap bodies");
}
