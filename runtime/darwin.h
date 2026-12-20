#pragma once
#include <stdint.h>

typedef uint32_t u32;
u32 rattle_page_size(void);
u32 rattle_emit(u32 value);
uintptr_t rattle_map_scratch(uintptr_t size);
u32 rattle_release_scratch(uintptr_t address);
