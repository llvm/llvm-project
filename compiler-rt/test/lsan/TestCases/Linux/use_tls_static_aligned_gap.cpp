// Test that static TLS blocks separated by an alignment gap larger than the
// smaller module's alignment remain in the LSan root set. On Variant II TLS
// targets (e.g. i386), glibc aligns a 64-byte-aligned DSO downward and can
// backfill a 1-byte-aligned DSO into the padding, leaving a gap larger than 1
// byte between the two blocks.
//
// UNSUPPORTED: android
//
// RUN: mkdir -p %t.dir
// RUN: %clangxx -DBUILD_DSO1 -fPIC -shared %s -o %dynamiclib1
// RUN: %clangxx -DBUILD_DSO2 -fPIC -shared %s -o %dynamiclib2
// RUN: %clangxx_lsan %s %ld_flags_rpath_exe1 %ld_flags_rpath_exe2 -o %t.dir/exe
// RUN: %env_lsan_opts="report_objects=1:use_stacks=0:use_registers=0:use_tls=0" not %run %t.dir/exe 2>&1 | FileCheck %s
// RUN: %env_lsan_opts="report_objects=1:use_stacks=0:use_registers=0:use_tls=1" %run %t.dir/exe 2>&1
// RUN: %env_lsan_opts="" %run %t.dir/exe 2>&1

#if defined(BUILD_DSO1)
// Exceed glibc's static TLS surplus (1664 bytes) so a truncated scan misses
// ptr, and add a 1-byte tail so p_memsz is not a multiple of 64.
struct alignas(64) TlsBlock {
  void *ptr;
  char pad[4096 - sizeof(void *)];
};
__attribute__((tls_model("initial-exec"))) __thread TlsBlock dso1_block;
__attribute__((tls_model("initial-exec"), used)) __thread char dso1_tail;

extern "C" void StorePtr(void *p) { dso1_block.ptr = p; }
#elif defined(BUILD_DSO2)
alignas(1) __attribute__((tls_model("initial-exec"))) __thread char dso2_tls;

extern "C" char TouchDso2() { return dso2_tls; }
#else
#  include "sanitizer_common/print_address.h"
#  include <stdio.h>
#  include <stdlib.h>

extern "C" void StorePtr(void *p);
extern "C" char TouchDso2();

alignas(64) __attribute__((used)) __thread char main_tls[64];

int main() {
  main_tls[0] = TouchDso2();
  void *p = malloc(1337);
  StorePtr(p);
  print_address("Test alloc: ", 1, p);
  return 0;
}
// CHECK: Test alloc: [[ADDR:0x[0-9,a-f]+]]
// CHECK: LeakSanitizer: detected memory leaks
// CHECK: [[ADDR]] (1337 bytes)
// CHECK: SUMMARY: {{.*}}Sanitizer:
#endif
