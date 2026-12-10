// ArchLoop freestanding shim: x86-64 cross-compiles only. Compiled to assembly, never linked.
#pragma once
#include <stddef.h>
inline void* memcpy(void* d, const void* s, size_t n) { return __builtin_memcpy(d, s, n); }
inline void* memmove(void* d, const void* s, size_t n) { return __builtin_memmove(d, s, n); }
inline void* memset(void* d, int c, size_t n) { return __builtin_memset(d, c, n); }
inline int memcmp(const void* a, const void* b, size_t n) { return __builtin_memcmp(a, b, n); }
inline size_t strlen(const char* s) { return __builtin_strlen(s); }
