#include "darwin.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

_Static_assert(sizeof(void *) == 8 && _Alignof(__int128) == 16, "Darwin ARM64 layout");

u32 rattle_page_size(void) {
    return (u32)getpagesize();
}

u32 rattle_emit(u32 value) {
    return printf("%" PRIu32 "\n", value) >= 0 && fflush(stdout) == 0;
}

static _Thread_local void *scratch;
static _Thread_local size_t length;

uintptr_t rattle_map_scratch(uintptr_t size) {
    if (!size || scratch) return 0;
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return 0;
    scratch = p;
    length = size;
    return (uintptr_t)p;
}

u32 rattle_release_scratch(uintptr_t address) {
    if (!scratch || (uintptr_t)scratch != address || munmap(scratch, length)) return 0;
    scratch = NULL;
    length = 0;
    return 1;
}

_Static_assert(sizeof(RattleAllocation) == 16, "Result<*mut u8, AllocError> ABI");

RattleAllocation rattle_global_allocate(uintptr_t size, uintptr_t align) {
    if (!align || (align & (align - 1)) || size > PTRDIFF_MAX || align > PTRDIFF_MAX)
        return (RattleAllocation){1, NULL};
    if (!size) return (RattleAllocation){0, (void *)align};
    void *block;
    if (posix_memalign(&block, align < sizeof(void *) ? sizeof(void *) : align, size))
        return (RattleAllocation){1, NULL};
    return (RattleAllocation){0, block};
}

RattleAllocation rattle_global_allocate_zeroed(uintptr_t size, uintptr_t align) {
    RattleAllocation result = rattle_global_allocate(size, align);
    if (size && !result.error) memset(result.data, 0, size);
    return result;
}

void rattle_global_deallocate(void *block, uintptr_t size, uintptr_t align) {
    (void)align;
    if (size) free(block);
}

RattleAllocation rattle_global_reallocate(void *block, uintptr_t size, uintptr_t new_size, uintptr_t align) {
    RattleAllocation result = rattle_global_allocate(new_size, align);
    if (result.error) return result;
    if (size && new_size) memcpy(result.data, block, size < new_size ? size : new_size);
    rattle_global_deallocate(block, size, align);
    return result;
}
