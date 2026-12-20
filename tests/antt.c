// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0
// List prelude adapted from Rattle compiler/antt-facade/tests/libraries.rs.
#include "antt.h"
#include "facade.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define TEXT(s) (const uint8_t *)(s), strlen(s)

extern uint32_t rattle_block_col(uint32_t block, uint32_t lane);

static AnTT_Path *path(const char *name) {
    AnTT_Path *value = rattle_facade_new_path();
    rattle_facade_push_name(&value, TEXT(name));
    return value;
}

static void check_interface(const char *cache, const char *prelude) {
    const char *text = "from Prim.Native.Nat use ℕ\nabbrev pub block : ℕ\nblock = 127\n";
    AnTT_Names *names = rattle_facade_public_functions(TEXT(text));
    assert(rattle_facade_name_count(&names) == 1);
    AnTT_Bytes first = rattle_facade_name_at(&names, 0);
    assert(first.len == 5 && memcmp(first.data, "block", 5) == 0);
    rattle_facade_drop_names(names);

    AnTT_Path *library = path("Indices");
    AnTT_Files *files = rattle_facade_new_files();
    rattle_facade_add_file(&files, TEXT("Lib.antt"), TEXT(text), 0);
    AnTT_Project *project = rattle_facade_new_project();
    rattle_facade_add_files(&project, &library, files);
    rattle_facade_export(&project, &library);
    rattle_facade_drop_path(library);
    AnTT_Report *built = rattle_facade_check(project, TEXT(cache), 1);
    assert(rattle_facade_is_accepted(&built));
    AnTT_Bytes interface = rattle_facade_interface(&built);
    assert(rattle_facade_records_length(interface.data, interface.len) < interface.len);

    project = rattle_facade_new_project();
    rattle_facade_add_interface(&project, interface.data, interface.len);
    rattle_facade_drop_report(built);
    files = rattle_facade_new_files();
    library = path("Prelude");
    rattle_facade_add_file(&files, TEXT("Lib.antt"), TEXT(prelude), 1);
    rattle_facade_add_files(&project, &library, files);
    rattle_facade_drop_path(library);
    files = rattle_facade_new_files();
    library = path("Caller");
    rattle_facade_add_file(&files, TEXT("Lib.antt"),
        TEXT("from Prelude use ℕ, List, Option, some, more, end\n"
             "from Indices use block\n"
             "abbrev pub index : Option (List ℕ)\nindex = some (more block (more 3 end))\n"), 2);
    rattle_facade_add_files(&project, &library, files);
    rattle_facade_compute(&project, &library, TEXT("index"));
    rattle_facade_drop_path(library);
    AnTT_Report *linked = rattle_facade_check(project, TEXT(cache), 1);
    if (!rattle_facade_is_accepted(&linked)) {
        AnTT_Error *error = rattle_facade_error_at(&linked, 0);
        AnTT_Bytes message = rattle_facade_message(&error);
        fwrite(message.data, 1, message.len, stderr);
        rattle_facade_drop_error(error);
    }
    assert(rattle_facade_is_accepted(&linked));
    assert(rattle_facade_error_count(&linked) == 0);
    assert(rattle_facade_computed_count(&linked) == 1);
    AnTT_Bytes value = rattle_facade_computed_at(&linked, 0);
    assert(value.len == 2 && value.data[0] == 127 && value.data[1] == 3);
    assert(rattle_block_col(value.data[0], value.data[1]) == 511);
    rattle_facade_drop_report(linked);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *prelude =
        "pub from Prim.Native.Nat use ℕ, suc\n"
        "pub data List (A : Type 0) : Type 0 where\n"
        "  end : List A\n"
        "  more : A → List A → List A\n"
        "pub data Option (A : Type 0) : Type 0 where\n"
        "  none : Option A\n"
        "  some : A → Option A\n";
    assert(rattle_facade_records_length(TEXT("{}\n{}\nbody")) == 6);
    check_interface(argv[1], prelude);
    uint8_t bytes[] = {9, 9};
    const char *expr = "some (more (suc 126) (more 3 end))";
    assert(rattle_antt_compute(argv[1], prelude, expr, bytes, 1) == 2);
    assert(bytes[0] == 9 && bytes[1] == 9);
    assert(rattle_antt_compute(argv[1], prelude, expr, bytes, sizeof bytes) == 2);
    assert(bytes[0] == 127 && bytes[1] == 3);
    assert(rattle_block_col(bytes[0], bytes[1]) == 511);
    puts("PASS AnTT facade to ARM64 block_col");
}
