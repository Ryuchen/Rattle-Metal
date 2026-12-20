#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

// The pinned bootstrap numbers items across the standard library and compiler.
typedef struct { uint32_t depth; } CompilationConfig;
typedef struct { uint64_t bits; } ItemId;
typedef struct { uint8_t kind; uintptr_t offset; } DecodeError;
typedef struct { const uint8_t* data; uintptr_t length; } Bytes;
typedef struct { Bytes bytes; } Reader;
typedef struct { uint32_t count; Reader input; } RawList;
typedef struct { RawList raw; } Constants;
typedef struct { uintptr_t start, end; } Cut;
typedef struct { uint32_t index; } Ty;
typedef struct { bool flags[13]; } Settings;
extern CompilationConfig rattle_item_31937(uint32_t);
extern uint32_t rattle_item_31938(CompilationConfig);
extern bool rattle_item_31940(CompilationConfig, CompilationConfig);
extern ItemId rattle_item_32112(uint64_t);
extern uint64_t rattle_item_32113(ItemId);
extern DecodeError rattle_item_32516(uint8_t, uintptr_t);
extern uint8_t rattle_item_32517(const DecodeError*);
extern uintptr_t rattle_item_32518(const DecodeError*);
extern Reader rattle_item_32932(Bytes);
extern Constants rattle_item_32947(Bytes);
extern int64_t rattle_item_33016(const int64_t*);
extern uintptr_t rattle_item_34027(Cut);
extern uintptr_t rattle_item_34028(Cut);
extern bool rattle_item_34450(uint8_t);
extern bool rattle_item_34451(uint8_t);
extern Settings rattle_item_34943(void);
extern Ty rattle_item_34949(uint32_t);
extern uint32_t rattle_item_34950(Ty);

int main(void) {
    CompilationConfig a = rattle_item_31937(128), b = rattle_item_31937(256);
    assert(a.depth == 128 && rattle_item_31938(b) == 256);
    assert(rattle_item_31940(a, a) && !rattle_item_31940(a, b));
    ItemId item = rattle_item_32112(UINT64_C(0x82fedcba456789ab));
    assert(item.bits == UINT64_C(0x82fedcba456789ab));
    assert(rattle_item_32113((ItemId){UINT64_MAX}) == UINT64_MAX);
    DecodeError error = rattle_item_32516(4, UINT64_C(0x10000000f));
    assert(error.kind == 4 && error.offset == UINT64_C(0x10000000f));
    assert(rattle_item_32517(&error) == 4);
    assert(rattle_item_32518(&error) == UINT64_C(0x10000000f));
    const uint8_t data[] = {0x81, 0x0, 0xff};
    Reader reader = rattle_item_32932((Bytes){data, sizeof(data)});
    assert(reader.bytes.data == data && reader.bytes.length == sizeof(data));
    Constants constants = rattle_item_32947((Bytes){data, sizeof(data)});
    assert(constants.raw.count == 0 && constants.raw.input.bytes.data == data);
    assert(constants.raw.input.bytes.length == sizeof(data));
    int64_t element = INT64_MIN + 5;
    assert(rattle_item_33016(&element) == element);
    Cut cut = {17, UINT64_C(0x10000000f)};
    assert(rattle_item_34027(cut) == 17);
    assert(rattle_item_34028(cut) == UINT64_C(0x10000000f));
    for (uint8_t kind = 0; kind < 12; ++kind) {
        assert(rattle_item_34450(kind) == (kind >= 6));
        assert(rattle_item_34451(kind) == (kind == 4 || kind == 10));
    }
    Settings settings = rattle_item_34943();
    for (unsigned i = 0; i < 13; ++i) assert(!settings.flags[i]);
    Ty ty = rattle_item_34949(UINT32_C(0x80000001));
    assert(ty.index == UINT32_C(0x80000001));
    assert(rattle_item_34950((Ty){UINT32_MAX}) == UINT32_MAX);
    puts("PASS native IntTy classification, language settings and Ty indices");
    puts("PASS native CompilationConfig, ItemId, DecodeError, MIR Reader and Constants, element copy and parallel Cut");
}
