#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

typedef struct { uint8_t tag; const uint32_t *value; } Nullable;
extern const uint32_t *rattle_as_raw(const uint32_t*);
extern Nullable rattle_nullable(const uint32_t*, bool);
extern bool rattle_has_pointer(const Nullable*);
typedef struct { uint32_t row, col; } Point;
typedef struct { uint8_t first; uint32_t second; } BorrowedPair;
extern BorrowedPair rattle_borrow_pair(const BorrowedPair*);
extern uint16_t rattle_borrow_scalar(const uint16_t*);
typedef struct { uintptr_t key; Point point; } Entry;
typedef struct { uint8_t head; Point point; uintptr_t length; } Span;
_Static_assert(sizeof(Point) == 8 && sizeof(Span) == 24, "Darwin argument sizes");
_Static_assert(offsetof(Span, point) == 4 && offsetof(Span, length) == 16, "field alignment");

extern uint32_t rattle_select(uint32_t, uint32_t, uintptr_t);
extern uint32_t rattle_from_span(Span, uint32_t);
extern uint32_t rattle_from_point(Point);
extern uint32_t rattle_score_sum(uint32_t, uint32_t);

extern uintptr_t rattle_to_size(uint32_t);
extern Entry rattle_make_entry(uintptr_t, Point);
extern uintptr_t rattle_entry_value(Entry);
extern Point rattle_to_point(uint32_t, uint32_t);
extern Span rattle_to_span(Point, uintptr_t);
extern uint32_t rattle_round_trip(uint32_t, uint32_t, uintptr_t);
extern uint32_t rattle_score_wrapped(uint32_t);

typedef union {
    struct { uint8_t tag; uint32_t value; } small;
    struct { uint8_t tag; uintptr_t value; } wide;
} Choice;
typedef struct { _Alignas(16) uint32_t lo; uint32_t hi; } Aligned;
_Static_assert(sizeof(Choice) == 16 && offsetof(Choice, wide.value) == 8 && offsetof(Choice, small.value) == 4, "C union placement");
extern uintptr_t rattle_read(Choice, uintptr_t);
extern Choice rattle_choose(uint32_t, bool);
extern uint32_t rattle_sum(Aligned);
extern uint32_t rattle_call(uint32_t, bool);

extern uint8_t rattle_maybe_flag(bool, bool);
extern bool rattle_flag_or(uint8_t, bool);

extern int64_t rattle_widen_signed(int8_t);
extern uint32_t rattle_invoke_or(uint32_t (*callback)(uint32_t), uint32_t);
extern uint32_t rattle_sum_after_call(uint32_t (*callback)(uint32_t), const Point*);
static uint32_t add_two(uint32_t n) { return n + 2; }

typedef struct { uint32_t tag; Point payload; } MaybePoint;
extern uint32_t rattle_marked_sum(uint32_t, uint32_t);
extern uint32_t rattle_through_marker(uint32_t, uint32_t);
extern uint32_t rattle_point_or(MaybePoint, uint32_t);
extern const uint32_t* rattle_borrow_col(const Span*);
extern uint32_t rattle_replace_point(Span*, Point);
extern uint8_t rattle_wrap(uint8_t, bool);
extern uint32_t rattle_unwrap(uint8_t);
typedef struct { uint32_t key; uint8_t tag; } Mixed;
extern Mixed rattle_mixed(bool, bool, uint32_t);
extern uint32_t rattle_read_mixed(Mixed);
extern uint32_t rattle_read_borrowed(const Mixed*);
extern uint32_t rattle_local_col(uint32_t, uint32_t);
extern uint32_t rattle_borrowed_tuple(const BorrowedPair*);

extern int64_t rattle_signed_product(int64_t, int64_t);
extern int16_t rattle_delta(int16_t, int16_t);
extern uint8_t rattle_increase(uint8_t, uint8_t);
extern uint64_t rattle_wide(uint64_t, uint64_t);
extern bool rattle_below(int8_t, int8_t);
extern uint8_t rattle_invert(uint8_t);
extern bool rattle_allowed(bool, bool);

int main(void) {
    assert(rattle_signed_product(-2, INT64_C(1) << 62) == INT64_MIN);
    assert(rattle_delta(-32000, 768) == INT16_MIN);
    assert(rattle_increase(254, 1) == 255);
    assert(rattle_wide(UINT64_C(1) << 40, 3) == (UINT64_C(1) << 40));
    assert(rattle_below(-128, 1) && !rattle_below(1, -128));
    assert(rattle_invert(0x71) == 0x8e);
    assert(rattle_allowed(true, false) && !rattle_allowed(true, true));
    Span borrowed = {7, {19, 23}, UINTPTR_MAX};
    const uint32_t* col = rattle_borrow_col(&borrowed);
    assert(col == &borrowed.point.col);
    assert(rattle_replace_point(&borrowed, (Point){5, 11}) == 23);
    assert(*col == 11 && borrowed.point.row == 5);
    assert(borrowed.head == 7 && borrowed.length == UINTPTR_MAX);
    for (uint8_t i = 0; i <= 2; ++i) {
        assert(rattle_wrap(i, true) == i);
        assert(rattle_unwrap(i) == i);
    }
    assert(rattle_wrap(0, false) == UINT8_MAX);
    assert(rattle_unwrap(UINT8_MAX) == 3);
    Mixed byte = rattle_mixed(true, false, 42);
    Mixed data = rattle_mixed(false, true, 42);
    Mixed empty = rattle_mixed(false, false, 42);
    assert(byte.tag == 2 && rattle_read_mixed(byte) == 33);
    assert(data.tag == 1 && data.key == 42 && rattle_read_mixed(data) == 42);
    assert(empty.tag == 4 && rattle_read_mixed(empty) == 0);
    assert(rattle_read_borrowed(&byte) == 33);
    assert(rattle_read_borrowed(&data) == 42);
    assert(rattle_read_borrowed(&empty) == 0);
    assert(rattle_local_col(19, 31) == 19);
    BorrowedPair pair = {19, 0x89abcdef};
    assert(rattle_borrowed_tuple(&pair) == 0x89abcdef);
    BorrowedPair copy = rattle_borrow_pair(&pair);
    assert(copy.first == 19 && copy.second == 0x89abcdef);
    uint16_t packed[] = {0x81ef, 0xffff};
    assert(rattle_borrow_scalar(packed) == 0x81ef);
    assert(rattle_marked_sum(11, 31) == 42);
    assert(rattle_through_marker(17, 19) == 36);
    assert(rattle_point_or((MaybePoint){1, {7, 13}}, 31) == 20);
    assert(rattle_point_or((MaybePoint){0, {7, 13}}, 31) == 31);
    assert(rattle_widen_signed(-128) == -128);
    assert(rattle_invoke_or(NULL, 19) == 19);
    assert(rattle_invoke_or(add_two, 19) == 21);
    assert(rattle_sum_after_call(add_two, &(Point){17, 23}) == 42);
    Span span = {3, {11, 31}, UINTPTR_MAX};
    assert(rattle_select(11, 31, 9) == 11);
    assert(rattle_select(11, 31, 10) == 31);
    assert(rattle_from_point(span.point) == 42);
    assert(rattle_from_span(span, 99) == 31);
    span.length = 9;
    assert(rattle_from_span(span, 99) == 99);
    assert(rattle_score_sum(11, 31) == 20);
    assert(rattle_score_sum(31, 11) == 36);
    Point point = rattle_to_point(11, 31);
    assert(point.row == 11 && point.col == 31);
    assert(rattle_to_size(UINT32_MAX) == UINT32_MAX);
    Entry entry = rattle_make_entry(1ULL << 40, point);
    assert(entry.key == 1ULL << 40 && entry.point.row == 11 && entry.point.col == 31);
    assert(rattle_entry_value(entry) == (1ULL << 40) + 31);
    Span returned = rattle_to_span(point, UINTPTR_MAX);
    assert(returned.head == 3 && returned.point.row == 11 && returned.point.col == 31);
    assert(returned.length == UINTPTR_MAX);
    assert(rattle_round_trip(11, 31, 10) == 31);
    assert(rattle_round_trip(11, 31, 9) == 11);
    assert(rattle_score_wrapped(41) == 42);
    Choice small = rattle_choose(31, true);
    Choice none = rattle_choose(31, false);
    Choice wide = {.wide = {201, UINTPTR_MAX}};
    assert(small.small.tag == 19 && small.small.value == 31);
    assert(none.small.tag == 3 && rattle_read(none, 42) == 42);
    assert(rattle_read(small, 42) == 31);
    assert(rattle_read(wide, 42) == UINTPTR_MAX);
    assert(rattle_sum((Aligned){11, 31}) == 42);
    assert(rattle_call(10, true) == 11 && rattle_call(10, false) == 20);
    assert(rattle_maybe_flag(false, true) == 0);
    assert(rattle_maybe_flag(true, true) == 1);
    assert(rattle_maybe_flag(true, false) == 2);
    assert(!rattle_flag_or(0, true) && rattle_flag_or(1, false));
    assert(!rattle_flag_or(2, false) && rattle_flag_or(2, true));
    const uint32_t number = 31;
    assert(rattle_as_raw(&number) == &number);
    Nullable some = rattle_nullable(NULL, true), absent_ptr = rattle_nullable(NULL, false);
    assert(some.tag == 1 && !some.value && rattle_has_pointer(&some));
    assert(absent_ptr.tag == 0 && !rattle_has_pointer(&absent_ptr));
    puts("PASS Darwin aggregates, enum tags, alignment and generic callbacks");
}
