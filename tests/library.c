#include "darwin.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

// Item numbers come from the pinned core declaration table.
extern uint32_t rattle_item_162(void);
extern bool rattle_item_176(uint32_t);
extern bool rattle_item_177(uint32_t);
extern bool rattle_item_206(uint8_t);
extern uint8_t rattle_item_212(uint8_t);
extern uint8_t rattle_item_213(uint8_t, uint8_t);
typedef struct { uint64_t secs; uint32_t nanos; } Duration;
extern uint32_t rattle_item_1386(const Duration*);
extern uint32_t rattle_item_1387(const Duration*);
extern uint8_t rattle_item_17234(const uint8_t*);

extern RattleAllocation rattle_item_18194(uintptr_t, uintptr_t);
extern RattleAllocation rattle_item_18195(uintptr_t, uintptr_t);
extern void rattle_item_18196(void *, uintptr_t, uintptr_t);
extern RattleAllocation rattle_item_18197(void *, uintptr_t, uintptr_t, uintptr_t);

int main(void) {
    RattleAllocation empty = rattle_item_18194(0, 64);
    assert(!empty.error && (uintptr_t)empty.data == 64);
    rattle_item_18196(empty.data, 0, 64);
    RattleAllocation block = rattle_item_18195(17, 64);
    assert(!block.error && block.data && (uintptr_t)block.data % 64 == 0);
    uint8_t *bytes = block.data;
    for (unsigned i = 0; i < 17; ++i) {
        assert(bytes[i] == 0);
        bytes[i] = i + 1;
    }
    RattleAllocation grown = rattle_item_18197(bytes, 17, 129, 64);
    assert(!grown.error && grown.data && (uintptr_t)grown.data % 64 == 0);
    assert(((uint8_t *)grown.data)[16] == 17);
    RattleAllocation failed = rattle_item_18197(grown.data, 129, SIZE_MAX, 64);
    assert(failed.error == 1 && !failed.data);
    RattleAllocation shrunk = rattle_item_18197(grown.data, 129, 5, 64);
    assert(!shrunk.error && shrunk.data && (uintptr_t)shrunk.data % 64 == 0);
    for (unsigned i = 0; i < 5; ++i) assert(((uint8_t *)shrunk.data)[i] == i + 1);
    rattle_item_18196(shrunk.data, 5, 64);
    puts("PASS Darwin alloc, zeroing, alignment and resize failure preservation");

    assert(rattle_item_162() == 0x10ffff);
    assert(rattle_item_176(0x2002) && !rattle_item_176(0x200b));
    assert(rattle_item_177(0x9f) && !rattle_item_177(0xa0));
    for (uint8_t i = 0; i < 3; ++i) {
        assert(rattle_item_17234(&i) == i);
        assert(rattle_item_206(i) == (i == 1));
        assert(rattle_item_212(i) == 2 - i);
        for (uint8_t j = 0; j < 3; ++j) {
            assert(rattle_item_213(i, j) == (i == 1 ? j : i));
        }
    }
    Duration elapsed = {UINT64_C(0x100000001), 987654321};
    assert(rattle_item_1386(&elapsed) == 987);
    assert(rattle_item_1387(&elapsed) == 987654);
    puts("PASS cached core char, Ordering and Duration bodies on Darwin");
}
