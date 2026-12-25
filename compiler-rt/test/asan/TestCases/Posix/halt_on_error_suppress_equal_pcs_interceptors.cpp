// Test that recovery mode deduplicates reports from __asan_memset and from
// the strlen and memcmp interceptors per call site.
//
// RUN: %clangxx_asan -fsanitize-recover=address %s -o %t
// RUN: %env_asan_opts=halt_on_error=false %run %t > %t.log 2>&1
// RUN: FileCheck %s < %t.log
// RUN: grep 'ERROR: AddressSanitizer' %t.log | count 6

#include <string.h>

volatile size_t overflowing_size = 11;
char unterminated[10] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
char comparand[11];
volatile size_t length_sink;
volatile int compare_sink;

__attribute__((noinline)) void memset_site_a() {
  char buffer[10];
  memset(buffer, 0, overflowing_size);
}

__attribute__((noinline)) void memset_site_b() {
  char buffer[10];
  memset(buffer, 0, overflowing_size);
}

__attribute__((noinline)) void strlen_site_a() {
  length_sink = strlen(unterminated);
}

__attribute__((noinline)) void strlen_site_b() {
  length_sink = strlen(unterminated);
}

__attribute__((noinline)) void memcmp_site_a() {
  compare_sink = memcmp(unterminated, comparand, overflowing_size);
}

__attribute__((noinline)) void memcmp_site_b() {
  compare_sink = memcmp(unterminated, comparand, overflowing_size);
}

int main() {
  memset_site_a();
  memset_site_a();
  memset_site_b();
  memset_site_b();
  strlen_site_a();
  strlen_site_a();
  strlen_site_b();
  strlen_site_b();
  memcmp_site_a();
  memcmp_site_a();
  memcmp_site_b();
  memcmp_site_b();
  return 0;
}

// CHECK:      ERROR: AddressSanitizer: stack-buffer-overflow
// CHECK-NEXT: WRITE of size 11
// CHECK:      in memset_site_a
// CHECK:      ERROR: AddressSanitizer: stack-buffer-overflow
// CHECK-NEXT: WRITE of size 11
// CHECK:      in memset_site_b
// CHECK:      ERROR: AddressSanitizer: global-buffer-overflow
// CHECK-NEXT: READ of size 11
// CHECK:      in strlen_site_a
// CHECK:      ERROR: AddressSanitizer: global-buffer-overflow
// CHECK-NEXT: READ of size 11
// CHECK:      in strlen_site_b
// CHECK:      ERROR: AddressSanitizer: global-buffer-overflow
// CHECK-NEXT: READ of size 11
// CHECK:      in memcmp_site_a
// CHECK:      ERROR: AddressSanitizer: global-buffer-overflow
// CHECK-NEXT: READ of size 11
// CHECK:      in memcmp_site_b
