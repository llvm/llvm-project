// This test checks that the happens-before modeling for `dispatch_block_wait`
// and `dispatch_block_notify` is not too strong (e.g., on a timed-out wait or
// between concurrent notify callbacks). If it were, TSan would incorrectly fail
// to report these data races.

// RUN: %clang_tsan %s -o %t
// RUN: %deflake %run %t 2>&1 | FileCheck %s

#include <Block.h>
#include <assert.h>
#include <dispatch/dispatch.h>

#include "../test.h"

long timeout_global;
long notify_global;

int main() {
  fprintf(stderr, "Hello world.\n");
  print_address("timeout_addr=", 1, &timeout_global);
  print_address("notify_addr=", 1, &notify_global);

  dispatch_queue_t q =
      dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);

  // 1. Timed-out dispatch_block_wait must not establish synchronization.
  {
    invisible_barrier_t b_start, b_end;
    barrier_init(&b_start, 2);
    barrier_init(&b_end, 2);
    invisible_barrier_t *p_start = &b_start;
    invisible_barrier_t *p_end = &b_end;

    dispatch_block_t block = dispatch_block_create(0, ^{
      timeout_global = 1;
      barrier_wait(p_start);
      barrier_wait(p_end);
    });
    dispatch_async(q, block);
    barrier_wait(p_start);

    long ret = dispatch_block_wait(block, DISPATCH_TIME_NOW);
    assert(ret != 0);
    timeout_global = 2;

    barrier_wait(p_end);
    ret = dispatch_block_wait(block, DISPATCH_TIME_FOREVER);
    assert(ret == 0);
    Block_release(block);
  }

  // 2. Two dispatch_block_notify callbacks on a concurrent queue are not
  // barriers and must still report races between each other.
  {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    invisible_barrier_t b_notify;
    barrier_init(&b_notify, 2);
    invisible_barrier_t *p_notify = &b_notify;

    dispatch_block_t block = dispatch_block_create(0, ^{
                                                   });
    dispatch_block_notify(block, q, ^{
      notify_global = 1;
      barrier_wait(p_notify);
      dispatch_semaphore_signal(done);
    });
    dispatch_block_notify(block, q, ^{
      barrier_wait(p_notify);
      notify_global = 2;
      dispatch_semaphore_signal(done);
    });
    dispatch_async(q, block);
    Block_release(block);

    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_release(done);
  }

  fprintf(stderr, "Done.\n");
  return 0;
}

// CHECK: Hello world.
// CHECK: timeout_addr=[[TADDR:0x[0-9,a-f]+]]
// CHECK: notify_addr=[[NADDR:0x[0-9,a-f]+]]
// CHECK: WARNING: ThreadSanitizer: data race
// CHECK: Location is global 'timeout_global' {{(of size 8 )?}}at [[TADDR]]
// CHECK: WARNING: ThreadSanitizer: data race
// CHECK: Location is global 'notify_global' {{(of size 8 )?}}at [[NADDR]]
// CHECK: Done.
