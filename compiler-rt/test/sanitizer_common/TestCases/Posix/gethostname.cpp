// RUN: %clangxx -O0 %s -o %t
// RUN: %run %t
// RUN: %if msan %{ %run %t msan %}
// RUN: %if asan %{ not %run %t asan 2>&1 | FileCheck %s --check-prefix=ASAN %}

#include <assert.h>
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
  return 0;
}
