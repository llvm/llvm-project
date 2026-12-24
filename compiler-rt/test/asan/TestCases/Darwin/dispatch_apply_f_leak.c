// RUN: %clang_asan %s -o %t
// RUN: %run %t 2>&1 | FileCheck %s

#include <dispatch/dispatch.h>
#include <sanitizer/allocator_interface.h>
#include <stdio.h>

enum { kWarmupCalls = 100, kCalls = 10000 };

static void work(void *ctx, size_t i) {}

static void call_dispatch_apply_f(int calls) {
  dispatch_queue_t queue = dispatch_get_global_queue(0, 0);
  for (int i = 0; i < calls; ++i)
    dispatch_apply_f(1, queue, NULL, work);
}

int main(void) {
  call_dispatch_apply_f(kWarmupCalls);
  size_t before = __sanitizer_get_current_allocated_bytes();
  call_dispatch_apply_f(kCalls);
  size_t after = __sanitizer_get_current_allocated_bytes();

  if (after > before && after - before >= kCalls * sizeof(void *)) {
    fprintf(stderr, "leaked %zu bytes\n", after - before);
    return 1;
  }
  fprintf(stderr, "no leak\n");
  // CHECK: no leak
  return 0;
}
