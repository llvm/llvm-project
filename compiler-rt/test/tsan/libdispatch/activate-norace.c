// This test checks that a happens-before relationship is observed between
// `dispatch_activate` on an initially inactive queue and subsequent executions
// of blocks associated with that queue. Failing to model this would result in
// false positive data race reports.

// RUN: %clang_tsan %s -o %t
// RUN: %run %t 2>&1 | FileCheck %s --implicit-check-not='ThreadSanitizer'

#include <dispatch/dispatch.h>
#include <stdio.h>
#include <stdlib.h>

int some_global;

int main(void) {
  fprintf(stderr, "Hello world.\n");
  dispatch_semaphore_t done = dispatch_semaphore_create(0);

  dispatch_queue_t q =
      dispatch_queue_create("activate.serial", DISPATCH_QUEUE_SERIAL_INACTIVE);

  dispatch_async(q, ^{
    if (some_global != 1)
      abort();
    serial_global = 2;
    dispatch_semaphore_signal(done);
  });

  some_global = 1;
  dispatch_activate(q);
  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);

  if (some_global != 2)
    abort();

  dispatch_release(q);

  fprintf(stderr, "Done.\n");
  return 0;
}

// CHECK: Hello world.
// CHECK: Done.
