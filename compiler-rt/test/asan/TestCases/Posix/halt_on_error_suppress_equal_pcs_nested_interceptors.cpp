// Test that recovery mode reports one error when two sprintf call sites reach
// the same check through the nested vsprintf interceptor. This test documents
// the existing undesirable behavior.  The preferred behavior would be to log
// both reports.
//
// RUN: %clangxx_asan -fsanitize-recover=address %s -o %t
// RUN: %env_asan_opts=halt_on_error=false %run %t 2>&1 | FileCheck %s

#include <stdio.h>

volatile int ten_digits = 1234567890;
char destination[10];

__attribute__((noinline)) void sprintf_site_a() {
  sprintf(destination, "%d", ten_digits);
}

__attribute__((noinline)) void sprintf_site_b() {
  sprintf(destination, "%d", ten_digits);
}

int main() {
  sprintf_site_a();
  sprintf_site_b();
  return 0;
}

// CHECK:      ERROR: AddressSanitizer: global-buffer-overflow
// CHECK-NEXT: WRITE of size 11
// CHECK:      in sprintf_site_a
// CHECK-NOT:  ERROR: AddressSanitizer
