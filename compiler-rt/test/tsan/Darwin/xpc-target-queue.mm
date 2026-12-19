// Check that an XPC event handler is ordered with synchronous blocks.
// The blocks run on the connection's queue, or a serial queue in the chain.
// - A block submitted before the message happens-before the handler.
// - The handler happens-before a block submitted after the message.
// - Queues tested:
//   - serial
//   - workloop
//   - concurrent, targeting a serial queue
//   - concurrent, with barrier blocks

// RUN: %clangxx_tsan %s -o %t
// RUN: %run %t 2>&1 | FileCheck %s --implicit-check-not='ThreadSanitizer'

// UNSUPPORTED: ios

#include <dispatch/dispatch.h>
#include <stdio.h>
#include <unistd.h>
#include <xpc/xpc.h>

static long global;
static int ran;

static void check_ordering(
    const char *name, dispatch_queue_t handler_q, dispatch_queue_t sync_q,
    void (*sync_fn)(dispatch_queue_t, DISPATCH_NOESCAPE dispatch_block_t)) {
  __atomic_store_n(&ran, 0, __ATOMIC_RELAXED);
  xpc_connection_t listener = xpc_connection_create(NULL, handler_q);
  xpc_connection_set_event_handler(listener, ^(xpc_object_t peer) {
    if (xpc_get_type(peer) != XPC_TYPE_CONNECTION)
      return;
    xpc_connection_set_event_handler(peer, ^(xpc_object_t msg) {
      if (xpc_get_type(msg) == XPC_TYPE_DICTIONARY) {
        global += 5;
        __atomic_store_n(&ran, 1, __ATOMIC_RELAXED);
      }
    });
    // Set after the handler, so TSan must look up the queue at run time.
    xpc_connection_set_target_queue(peer, handler_q);
    xpc_connection_activate(peer);
  });
  xpc_connection_activate(listener);

  xpc_endpoint_t ep = xpc_endpoint_create(listener);
  xpc_connection_t client = xpc_connection_create_from_endpoint(ep);
  xpc_release(ep);
  xpc_connection_set_event_handler(client, ^(xpc_object_t e) {
    (void)e;
  });
  xpc_connection_activate(client);

  sync_fn(sync_q, ^{
    global = 10;
  });
  xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
  xpc_connection_send_message(client, msg);
  xpc_release(msg);

  // ran is relaxed, so only the queue orders the handler before the read.
  while (!__atomic_load_n(&ran, __ATOMIC_RELAXED))
    usleep(1000);
  __block long seen;
  sync_fn(sync_q, ^{
    seen = global;
  });

  xpc_connection_cancel(client);
  xpc_connection_cancel(listener);
  xpc_release(client);
  xpc_release(listener);
  fprintf(stderr, "%s: seen=%ld\n", name, seen);
}

int main() {
  dispatch_queue_t serial =
      dispatch_queue_create("xpc.test.serial", DISPATCH_QUEUE_SERIAL);
  dispatch_queue_t workloop = dispatch_workloop_create("xpc.test.workloop");
  dispatch_queue_t outer =
      dispatch_queue_create("xpc.test.outer", DISPATCH_QUEUE_SERIAL);
  dispatch_queue_t inner =
      dispatch_queue_create("xpc.test.inner", DISPATCH_QUEUE_CONCURRENT);
  dispatch_set_target_queue(inner, outer);
  dispatch_queue_t concurrent =
      dispatch_queue_create("xpc.test.concurrent", DISPATCH_QUEUE_CONCURRENT);

  check_ordering("serial_sync", serial, serial, dispatch_sync);
  check_ordering("workloop", workloop, workloop, dispatch_async_and_wait);
  check_ordering("target_hierarchy", inner, outer, dispatch_sync);
  check_ordering("concurrent_barrier", concurrent, concurrent,
                 dispatch_barrier_sync);

  dispatch_release(concurrent);
  dispatch_release(inner);
  dispatch_release(outer);
  dispatch_release(workloop);
  dispatch_release(serial);
  fprintf(stderr, "Done.\n");
  return 0;
}

// CHECK: serial_sync: seen=15
// CHECK: workloop: seen=15
// CHECK: target_hierarchy: seen=15
// CHECK: concurrent_barrier: seen=15
// CHECK: Done.
