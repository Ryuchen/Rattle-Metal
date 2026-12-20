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
extern uint8_t rattle_item_17234(const uint8_t*);

int main(void) {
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
    puts("PASS cached core char and Ordering bodies on Darwin");
}
