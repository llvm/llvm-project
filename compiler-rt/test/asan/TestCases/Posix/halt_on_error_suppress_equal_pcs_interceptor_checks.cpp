// Test that recovery mode reports errors from different checks separately
// when they are reached from one memcpy call site, or from different sprintf
// call sites through the nested vsprintf interceptor.
//
// RUN: %clangxx_asan -fsanitize-recover=address %s -o %t
// RUN: %env_asan_opts=halt_on_error=false %run %t same-call-site 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SAME-CALL-SITE
// RUN: %env_asan_opts=halt_on_error=false %run %t nested 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NESTED

#include <stdio.h>
#include <string.h>

volatile size_t overflowing_size = 11;
volatile int ten_digits = 1234567890;
char unterminated[10] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
char small[10];
char large[32];

__attribute__((noinline)) void copy(char *to, const char *from) {
  memcpy(to, from, overflowing_size);
}

__attribute__((noinline)) void sprintf_overflowing_destination() {
  sprintf(small, "%d", ten_digits);
}

__attribute__((noinline)) void sprintf_overreading_argument() {
  sprintf(large, "<%s>", unterminated);
}

int main(int argc, char **argv) {
  if (argv[1][0] == 's') {
    copy(large, unterminated);
    copy(small, large);
  } else {
    sprintf_overflowing_destination();
    sprintf_overreading_argument();
  }
  return 0;
}

// SAME-CALL-SITE:      ERROR: AddressSanitizer: global-buffer-overflow
// SAME-CALL-SITE-NEXT: READ of size 11
// SAME-CALL-SITE:      in copy
// SAME-CALL-SITE:      ERROR: AddressSanitizer: global-buffer-overflow
// SAME-CALL-SITE-NEXT: WRITE of size 11
// SAME-CALL-SITE:      in copy

// NESTED:      ERROR: AddressSanitizer: global-buffer-overflow
// NESTED-NEXT: WRITE of size 11
// NESTED:      in sprintf_overflowing_destination
// NESTED:      ERROR: AddressSanitizer: global-buffer-overflow
// NESTED-NEXT: READ of size 11
// NESTED:      in sprintf_overreading_argument
