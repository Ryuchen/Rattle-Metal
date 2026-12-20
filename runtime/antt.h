#pragma once
#include <stddef.h>
#include <stdint.h>

// Returns SIZE_MAX on failure, otherwise the required byte count. Short buffers stay untouched.
size_t rattle_antt_compute(const char *cache, const char *prelude, const char *expression,
                           uint8_t *output, size_t capacity);
