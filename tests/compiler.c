#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

// The pinned bootstrap numbers items across the standard library and compiler.
typedef struct { uint32_t depth; } CompilationConfig;
typedef struct { uint64_t bits; } ItemId;
extern CompilationConfig rattle_item_31937(uint32_t);
extern uint32_t rattle_item_31938(CompilationConfig);
extern bool rattle_item_31940(CompilationConfig, CompilationConfig);
extern ItemId rattle_item_32112(uint64_t);
extern uint64_t rattle_item_32113(ItemId);

int main(void) {
    CompilationConfig a = rattle_item_31937(128), b = rattle_item_31937(256);
    assert(a.depth == 128 && rattle_item_31938(b) == 256);
    assert(rattle_item_31940(a, a) && !rattle_item_31940(a, b));
    ItemId item = rattle_item_32112(UINT64_C(0x82fedcba456789ab));
    assert(item.bits == UINT64_C(0x82fedcba456789ab));
    assert(rattle_item_32113((ItemId){UINT64_MAX}) == UINT64_MAX);
    puts("PASS native compiler limits::CompilationConfig and base::ItemId");
}
