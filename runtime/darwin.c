#include "darwin.h"
#include <inttypes.h>
#include <stdio.h>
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
