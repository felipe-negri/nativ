/* forced into every web-build file (-include): the few POSIX calls Emscripten lacks */
#pragma once
#include <pthread.h>
#include <string.h>
static inline int pthread_getname_np(pthread_t t, char *n, size_t len) { (void)t; if (len) n[0] = 0; return 0; }
static inline int pthread_setname_np(pthread_t t, const char *n) { (void)t; (void)n; return 0; }
