// Test which part of the buffer memrchr checks when it finds a match: from
// the match to the end of the buffer, and nothing before the match.

// RUN: %clang_asan %s -o %t
// RUN: %run %t before 2>&1 | FileCheck %s --check-prefix=OK
// RUN: not %run %t after 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: not %run %t miss 2>&1 | FileCheck %s --check-prefix=MISS

// memrchr is only intercepted on Linux, FreeBSD, and NetBSD.
// REQUIRES: linux || freebsd || netbsd

#define _GNU_SOURCE
#include <assert.h>
#include <sanitizer/asan_interface.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  assert(argc == 2);
  char *buf = (char *)malloc(64);
  memset(buf, 'x', 64);
  buf[16] = 'n';
  // One poisoned granule in front of the match, or after it.
  size_t pos = !strcmp(argv[1], "before") ? 8 : 24;
  int c = !strcmp(argv[1], "miss") ? 'z' : 'n';
  __asan_poison_memory_region(buf + pos, 8);
  char *r = memrchr(buf, c, 64);
  // BAD: ERROR: AddressSanitizer: use-after-poison
  // BAD: READ of size 48
  // BAD: #{{[01]}} {{.*}} in {{(wrap_|_?__interceptor_)?}}memrchr
  // MISS: ERROR: AddressSanitizer: use-after-poison
  // MISS: READ of size 64
  // MISS: #{{[01]}} {{.*}} in {{(wrap_|_?__interceptor_)?}}memrchr
  assert(r == (!strcmp(argv[1], "miss") ? NULL : buf + 16));
  __asan_unpoison_memory_region(buf + pos, 8);
  free(buf);
  // OK-NOT: AddressSanitizer
  // OK: done
  fprintf(stderr, "done\n");
  return 0;
}
