#include "darwin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const unsigned arity;
u32 run(const u32 *args);

int main(int argc, char **argv) {
    if ((unsigned)(argc - 1) != arity) {
        fprintf(stderr, "expected %u unsigned arguments\n", arity);
        return 64;
    }
    u32 args[8];
    for (unsigned i = 0; i < arity; i++) {
        const char *text = argv[i + 1];
        unsigned long value = strtoul(text, NULL, 10);
        if (!*text || text[strspn(text, "0123456789")] || value > UINT32_MAX) {
            fprintf(stderr, "invalid u32 at argument %u\n", i + 1);
            return 64;
        }
        args[i] = (u32)value;
    }
    if (!rattle_emit(run(args))) {
        perror("stdout");
        return 74;
    }
    return 0;
}
