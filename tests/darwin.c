#include "darwin.h"
#include <assert.h>
#include <pthread.h>
#include <unistd.h>

static void *worker(void *parent) {
    assert(!rattle_release_scratch((uintptr_t)parent));
    uintptr_t address = rattle_map_scratch(rattle_page_size());
    assert(address && address != (uintptr_t)parent);
    u32 *word = (u32 *)address;
    assert(*word == 0);
    *word = 42;
    assert(*(u32 *)parent == 7);
    assert(rattle_release_scratch(address));
    return NULL;
}

int main(void) {
    assert(rattle_global_allocate(8, 0).error == 1);
    assert(rattle_global_allocate(8, 3).error == 1);
    assert(rattle_page_size() == (u32)getpagesize());
    assert(!rattle_map_scratch(0));
    uintptr_t address = rattle_map_scratch(rattle_page_size());
    assert(address && !rattle_map_scratch(1));
    u32 *word = (u32 *)address;
    *word = 7;
    pthread_t thread;
    assert(pthread_create(&thread, NULL, worker, word) == 0);
    assert(pthread_join(thread, NULL) == 0);
    assert(*word == 7);
    assert(!rattle_release_scratch(address + 1));
    assert(rattle_release_scratch(address));
    assert(!rattle_release_scratch(address));
}
