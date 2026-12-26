// RUN: %clangxx -O0 -fno-builtin %s -o %t && %run %t
// RUN: not --crash %run %t strcpy_chk_fail 2>&1 | FileCheck %s --check-prefix=STRCPY_CHK_FAIL
// RUN: %if msan %{ %env_tool_opts=strict_string_checks=1 not %run %t strcpy_uninit 2>&1 | FileCheck %s --check-prefix=STRCPY_UNINIT %}

// RUN: %clangxx -O2 -fno-builtin %s -o %t && %run %t
// RUN: not --crash %run %t strcpy_chk_fail 2>&1 | FileCheck %s --check-prefix=STRCPY_CHK_FAIL
// RUN: %if msan %{ %env_tool_opts=strict_string_checks=1 not %run %t strcpy_uninit 2>&1 | FileCheck %s --check-prefix=STRCPY_UNINIT %}

// REQUIRES: glibc

#include <assert.h>
#include <string.h>

#include "sanitizer_common/sanitizer_specific.h"

extern "C" char *__strcpy_chk(char *dest, const char *src, size_t destlen);

int main(int argc, char **argv) {
  char src[sizeof("str")];
  char dest[10];

  memcpy(src, "str", sizeof(src));

  if (argc > 1 && strcmp(argv[1], "strcpy_uninit") == 0) {
#if __has_feature(memory_sanitizer)
    __msan_poison(src, sizeof(src));
#endif
    __strcpy_chk(dest, src, sizeof(dest));
    // STRCPY_UNINIT: WARNING: MemorySanitizer: use-of-uninitialized-value
    return 0;
  }

  if (argc > 1 && strcmp(argv[1], "strcpy_chk_fail") == 0) {
    __strcpy_chk(dest, src, sizeof(src) - 1);
    // STRCPY_CHK_FAIL: buffer overflow detected
    return 0;
  }
  // Exact fit, including the terminating NUL.
  assert(__strcpy_chk(dest, src, sizeof(src)) == dest);
  assert(strcmp(dest, "str") == 0);
#if __has_feature(memory_sanitizer)
  assert(__msan_test_shadow(dest, sizeof(dest)) == 4);
#endif

  return 0;
}
