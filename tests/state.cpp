#include "rattle_state.h"
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <unistd.h>

static_assert(sizeof(void*) == 8 && alignof(void*) == 8 && alignof(__int128) == 16);
static_assert(std::endian::native == std::endian::little);

static rattle::Commit native;
static rattle::Range draft;
static std::array<int, 4> ids;
static unsigned emitted;

extern "C" {
void rattle_settle(unsigned, unsigned, unsigned, unsigned);
unsigned rattle_verify(unsigned, unsigned, unsigned);
unsigned rattle_checkpoint(unsigned, unsigned, unsigned);
unsigned rattle_resume(unsigned, unsigned, unsigned);
unsigned rattle_delivery(unsigned, unsigned, unsigned);

unsigned rattle_token(unsigned i) { return ids.at(i); }
void rattle_position(unsigned end, unsigned accepted) {
    native.offset = end;
    native.accepted = accepted;
}
void rattle_history(unsigned prev, unsigned older) {
    native.prev = prev;
    native.older = older;
}
void rattle_rollback(unsigned checkpoint, unsigned ple) {
    native.checkpoint = checkpoint;
    native.ple = ple;
    native.restore = true;
}
void rattle_draft_range(unsigned begin, unsigned end) { draft = {begin, end}; }
unsigned rattle_emit(unsigned token) { ++emitted; return token == 42; }
}

int main() {
    assert(getpagesize() == 16384);
    for (unsigned start : {127, 2047, 16383, 262140}) {
        for (unsigned width = 1; width <= 4; ++width) {
            for (unsigned keep = 1; keep <= width; ++keep) {
                for (unsigned reset = 0; reset <= width; ++reset) {
                    ids = {311, 312, 313, 314};
                    if (reset < width) ids[reset] = 248044;
                    unsigned prev = 310, older = 309;
                    for (unsigned i = 0; i < keep; ++i) {
                        older = ids[i] == 248044 ? 248044 : prev;
                        prev = ids[i];
                    }
                    rattle::Commit plan{};
                    rattle::settle(start + width, width, keep, 310, ids.data(), plan);
                    assert(plan.prev == prev && plan.older == older);
                    assert(plan.offset == start + keep && plan.accepted == keep - 1);
                    assert(plan.restore == (keep < width));
                    native = {};
                    rattle_settle(start + width, width, keep, 310);
                    assert(native.offset == plan.offset && native.accepted == plan.accepted);
                    assert(native.prev == plan.prev && native.older == plan.older);
                    assert(native.restore == plan.restore && native.checkpoint == plan.checkpoint);
                    assert(native.ple == plan.ple);
                    assert(rattle_verify(width, keep, 999) == 0);
                    if (plan.restore) {
                        assert(plan.ple == keep && plan.checkpoint == keep - 1);
                        assert(rattle_verify(width, keep, ids[keep]) == 1);
                        assert(rattle::verify(width, keep, ids[keep], ids.data()) == 1);
                    }
                    assert(rattle::verify(width, keep, 999, ids.data()) == 0);
                }
            }
        }
    }
    assert(rattle::checkpoint(513, 513, 128));
    assert(!rattle::checkpoint(512, 4096, 128));
    assert(!rattle::checkpoint(1536, 4096, 128));
    assert(!rattle::checkpoint(2048, 4096, 768));
    assert(rattle::checkpoint(2048, 4096, 128));
    for (unsigned end : {512, 513, 1024, 1536, 2048, 4096}) {
        for (unsigned chunk : {128, 768}) {
            assert(rattle_checkpoint(end, 4096, chunk) == rattle::checkpoint(end, 4096, chunk));
        }
    }
    rattle::Range range;
    assert(rattle::resume(2048, 2048, 2047, range));
    assert(rattle_resume(2048, 2048, 2047) == 1);
    assert(draft.begin == range.begin && draft.end == range.end);
    assert(range.begin == 2048 && range.end == 2048);
    assert(!rattle::resume(2050, 2048, 1792, range));
    assert(rattle_resume(2050, 2048, 1792) == 0);
    assert(draft.begin == range.begin && draft.end == range.end);
    assert(range.begin == 1793 && range.end == 2049);
    unsigned sent = 0;
    auto emit = [&](int id) { ++sent; return id == 42; };
    assert(rattle::delivery(248044, 1, 2, emit) == 0);
    assert(rattle::delivery(248046, 2, 2, emit) == 0);
    assert(sent == 0);
    assert(rattle::delivery(43, 1, 2, emit) == 0);
    assert(rattle::delivery(42, 2, 2, emit) == 1);
    assert(rattle::delivery(42, 1, 2, emit) == 2);
    assert(sent == 3);
    assert(rattle_delivery(248044, 1, 2) == 0 && rattle_delivery(248046, 2, 2) == 0);
    assert(emitted == 0);
    assert(rattle_delivery(43, 1, 2) == 0);
    assert(rattle_delivery(42, 2, 2) == 1 && rattle_delivery(42, 1, 2) == 2);
    assert(emitted == sent);
    puts("PASS Darwin ARM64 commit, rejection, history reset, checkpoint, resume and delivery");
}
