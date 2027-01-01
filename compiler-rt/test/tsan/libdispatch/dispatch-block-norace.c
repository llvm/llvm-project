// This test checks that a happens-before relationship is observed between the
// execution of a block created by `dispatch_block_create*` and a subsequent
// `dispatch_block_wait` or `dispatch_block_notify` callback. Failing to model
// this would result in a false positive data race report.

// RUN: %clang_tsan %s -o %t
// RUN: %run %t 2>&1 | FileCheck %s --implicit-check-not='ThreadSanitizer'

#include <Block.h>
#include <assert.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdio.h>

#if defined(__has_include) && __has_include(<sys/qos.h>)
#  define TEST_QOS_CLASS QOS_CLASS_DEFAULT
#else
#  define TEST_QOS_CLASS 0
#endif

long global;

static void *direct_worker(void *arg) {
  dispatch_block_t waiter = (dispatch_block_t)arg;
  global = 1;
  waiter();
  return NULL;
}

int main() {
  fprintf(stderr, "Hello world.\n");

  dispatch_queue_t q =
      dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
  dispatch_queue_t serial_q =
      dispatch_queue_create("dispatch.block.norace", DISPATCH_QUEUE_SERIAL);

  // 1. Direct invocation (waiter()) + dispatch_block_wait.
  {
    dispatch_block_t waiter = dispatch_block_create(0, ^{
                                                    });
    pthread_t t;
    pthread_create(&t, NULL, direct_worker, (void *)waiter);
    long ret = dispatch_block_wait(waiter, DISPATCH_TIME_FOREVER);
    assert(ret == 0);
    assert(global == 1);
    global = 2;
    pthread_join(t, NULL);
    Block_release(waiter);
  }

  // 2. dispatch_block_create (capturing stack block) + dispatch_async +
  // dispatch_block_wait.
  {
    long local = 2;
    long *p_local = &local;
    dispatch_block_t b = dispatch_block_create(0, ^{
      assert(global == *p_local);
      *p_local = 3;
      global = 3;
    });
    dispatch_async(q, b);
    long ret = dispatch_block_wait(b, DISPATCH_TIME_FOREVER);
    assert(ret == 0);
    assert(local == 3);
    assert(global == 3);
    global = 4;
    Block_release(b);
  }

  // 3. dispatch_block_create_with_qos_class + dispatch_async +
  // dispatch_block_wait.
  {
    dispatch_block_t b =
        dispatch_block_create_with_qos_class(0, TEST_QOS_CLASS, 0, ^{
          assert(global == 4);
          global = 5;
        });
    dispatch_async(q, b);
    long ret = dispatch_block_wait(b, DISPATCH_TIME_FOREVER);
    assert(ret == 0);
    assert(global == 5);
    global = 6;
    Block_release(b);
  }

  // 4. dispatch_block_notify (including releasing observed block immediately
  // and chaining into another dispatch_block_t + dispatch_block_wait).
  {
    dispatch_block_t first = dispatch_block_create(0, ^{
      assert(global == 6);
      global = 7;
    });
    dispatch_block_t second = dispatch_block_create(0, ^{
      assert(global == 7);
      global = 8;
    });
    dispatch_block_notify(first, serial_q, second);
    dispatch_async(q, first);
    Block_release(first);
    long ret = dispatch_block_wait(second, DISPATCH_TIME_FOREVER);
    assert(ret == 0);
    assert(global == 8);
    Block_release(second);
  }

  // 5. Multiple dispatch_block_notify observers on the same block.
  {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    long notify_a = 0;
    long notify_b = 0;
    long *pa = &notify_a;
    long *pb = &notify_b;

    dispatch_block_t b = dispatch_block_create(0, ^{
      global = 9;
    });
    dispatch_block_notify(b, q, ^{
      *pa = global;
      dispatch_semaphore_signal(done);
    });
    dispatch_block_notify(b, q, ^{
      *pb = global;
      dispatch_semaphore_signal(done);
    });
    dispatch_async(q, b);
    Block_release(b);

    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    assert(notify_a == 9);
    assert(notify_b == 9);
    dispatch_release(done);
  }

  // 6. dispatch_block_notify after observed block has already completed
  {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    long serial_val = 0;
    long *p_serial = &serial_val;

    dispatch_block_t b = dispatch_block_create(0, ^{
                                               });
    dispatch_async(q, b);
    long ret = dispatch_block_wait(b, DISPATCH_TIME_FOREVER);
    assert(ret == 0);

    // Write happens after `b` completed, so this is synchronized only by
    // dispatch_block_notify's own submit-to-callback edge.
    global = 10;
    dispatch_block_notify(b, serial_q, ^{
      assert(global == 10);
      *p_serial = 1;
    });
    dispatch_async(serial_q, ^{
      assert(*p_serial == 1);
      *p_serial = 2;
      dispatch_semaphore_signal(done);
    });
    Block_release(b);

    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    assert(serial_val == 2);
    dispatch_release(done);
  }

  // 7. Canceled dispatch block still completes wait/notify
  {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    dispatch_block_t b = dispatch_block_create(0, ^{
      assert(0 && "canceled block should not run");
    });
    dispatch_block_cancel(b);
    dispatch_block_notify(b, q, ^{
      dispatch_semaphore_signal(done);
    });
    dispatch_async(q, b);
    long ret = dispatch_block_wait(b, DISPATCH_TIME_FOREVER);
    assert(ret == 0);
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    Block_release(b);
    dispatch_release(done);
  }

  // 8. Invalid flags return NULL cleanly.
  {
    dispatch_block_t invalid = dispatch_block_create(~0UL, ^{
                                                     });
    assert(invalid == NULL);
    dispatch_block_t invalid_qos =
        dispatch_block_create_with_qos_class(~0UL, TEST_QOS_CLASS, 0,
                                             ^{
                                             });
    assert(invalid_qos == NULL);
  }

  dispatch_release(serial_q);
  fprintf(stderr, "Done.\n");
  return 0;
}

// CHECK: Hello world.
// CHECK: Done.
