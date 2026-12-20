#pragma once
#include <stdint.h>

typedef uint32_t u32;
u32 rattle_page_size(void);
u32 rattle_emit(u32 value);
uintptr_t rattle_map_scratch(uintptr_t size);
u32 rattle_release_scratch(uintptr_t address);

typedef struct {
    uint64_t error;
    void *data;
} RattleAllocation;

RattleAllocation rattle_global_allocate(uintptr_t size, uintptr_t align);
RattleAllocation rattle_global_allocate_zeroed(uintptr_t size, uintptr_t align);
RattleAllocation rattle_global_reallocate(void *block, uintptr_t size, uintptr_t new_size, uintptr_t align);
void rattle_global_deallocate(void *block, uintptr_t size, uintptr_t align);
