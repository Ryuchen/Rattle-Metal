#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct { uint32_t row, col; } Point;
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

int main(void) {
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
    puts("PASS nested Darwin arguments and returns, field writes and trait dispatch");
}
