// RUN: %clangxx -O0 %s -o %t
// RUN: %run %t
// RUN: %if msan %{ %run %t msan %}
// RUN: %if msan %{ %if glibc %{ %run %t msan_enametoolong %} %}
// RUN: %if msan %{ %if freebsd %{ %run %t msan_enametoolong %} %}
// RUN: %if asan %{ not %run %t asan 2>&1 | FileCheck %s --check-prefix=ASAN %}
// RUN: %if asan %{ %if glibc %{ not %run %t asan_enametoolong 2>&1 | FileCheck %s --check-prefix=ASAN-ENAMETOOLONG %} %}
// RUN: %if asan %{ %if freebsd %{ not %run %t asan_enametoolong 2>&1 | FileCheck %s --check-prefix=ASAN-ENAMETOOLONG %} %}

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if __has_feature(memory_sanitizer)
#  include <sanitizer/msan_interface.h>
#endif

int main(int argc, char **argv) {
  char name[1024];
  assert(gethostname(name, sizeof(name)) == 0);
  size_t len = strlen(name);
  assert(len + 1 < sizeof(name));

#if __has_feature(memory_sanitizer)
  if (argc == 2 && strcmp(argv[1], "msan") == 0) {
    assert(__msan_test_shadow(name, len + 2) == len + 1);
    return 0;
  }

  if (argc == 2 && strcmp(argv[1], "msan_enametoolong") == 0) {
    if (len > 0) {
      char short_name[1024];
      errno = 0;
      assert(gethostname(short_name, len) == -1);
      assert(errno == ENAMETOOLONG);
      assert(__msan_test_shadow(short_name, len + 1) == len);
    }
    return 0;
  }
#endif

#if __has_feature(address_sanitizer)
  if (argc == 2 && strcmp(argv[1], "asan") == 0) {
    char *buf = (char *)malloc(len + 1);
    assert(buf);
    // Leave room for the hostname bytes but not the terminating NUL.
    gethostname(buf + 1, len + 1);
    // ASAN: ERROR: AddressSanitizer: heap-buffer-overflow
    free(buf);
    return 0;
  }
#endif

#if __has_feature(address_sanitizer)
  if (argc == 2 && strcmp(argv[1], "asan_enametoolong") == 0) {
    if (len > 0) {
      char *buf = (char *)malloc(len);
      assert(buf);
      errno = 0;
      assert(gethostname(buf + 1, len) == -1);
      assert(errno == ENAMETOOLONG);
      // ASAN-ENAMETOOLONG: ERROR: AddressSanitizer: heap-buffer-overflow
      free(buf);
    }
    return 0;
  }
#endif

  return 0;
}
