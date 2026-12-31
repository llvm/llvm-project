// RUN: %clangxx -O0 %s -o %t
// RUN: %run %t
// RUN: %if msan %{ %run %t msan %}
// RUN: %if asan %{ not %run %t asan 2>&1 | FileCheck %s --check-prefix=ASAN %}

#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#if __has_feature(memory_sanitizer)
#  include <sanitizer/msan_interface.h>
#endif

int main(int argc, char **argv) {
  struct rusage usage;
  assert(getrusage(RUSAGE_SELF, &usage) == 0);

#if __has_feature(memory_sanitizer)
  if (argc == 2 && strcmp(argv[1], "msan") == 0) {
    char *buf = (char *)malloc(sizeof(struct rusage) + 1);
    assert(buf);
    assert(getrusage(RUSAGE_SELF, (struct rusage *)buf) == 0);
    assert(__msan_test_shadow(buf, sizeof(struct rusage) + 1) ==
           sizeof(struct rusage));
    free(buf);
    return 0;
  }
#endif

#if __has_feature(address_sanitizer)
  if (argc == 2 && strcmp(argv[1], "asan") == 0) {
    char *buf = (char *)malloc(sizeof(struct rusage) - 1);
    assert(buf);
    getrusage(RUSAGE_SELF, (struct rusage *)buf);
    // ASAN: ERROR: AddressSanitizer: heap-buffer-overflow
    free(buf);
    return 0;
  }
#endif
  return 0;
}
