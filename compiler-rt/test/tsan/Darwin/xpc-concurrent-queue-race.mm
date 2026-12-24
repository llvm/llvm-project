// Check that TSan still reports a race between an XPC event handler and
// another block on the same concurrent queue.
// - XPC orders one connection's event handlers with each other.
// - It does not order them with other blocks on that queue.

// RUN: %clangxx_tsan %s -o %t
// RUN: %deflake %run %t 2>&1 | FileCheck %s

// UNSUPPORTED: ios

#include <dispatch/dispatch.h>
#include <xpc/xpc.h>

#include "../test.h"

long global;

int main() {
  barrier_init(&barrier, 2);
  dispatch_queue_t concurrent =
      dispatch_queue_create("xpc.race.concurrent", DISPATCH_QUEUE_CONCURRENT);

  xpc_connection_t listener = xpc_connection_create(NULL, concurrent);
  xpc_connection_set_event_handler(listener, ^(xpc_object_t peer) {
    if (xpc_get_type(peer) != XPC_TYPE_CONNECTION)
      return;
    xpc_connection_set_target_queue(peer, concurrent);
    xpc_connection_set_event_handler(peer, ^(xpc_object_t msg) {
      if (xpc_get_type(msg) != XPC_TYPE_DICTIONARY)
        return;
      if (xpc_dictionary_get_bool(msg, "done")) {
        barrier_wait(&barrier);
        return;
      }
      global = 1;
    });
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

  xpc_object_t write_msg = xpc_dictionary_create(NULL, NULL, 0);
  xpc_connection_send_message(client, write_msg);
  xpc_release(write_msg);
  xpc_object_t done_msg = xpc_dictionary_create(NULL, NULL, 0);
  xpc_dictionary_set_bool(done_msg, "done", true);
  xpc_connection_send_message(client, done_msg);
  xpc_release(done_msg);

  // XPC delivers the messages in order, one handler at a time.
  // So past the barrier, the handler that wrote global has returned.
  barrier_wait(&barrier);

  __block long seen;
  dispatch_sync(concurrent, ^{
    seen = global;
    // CHECK: WARNING: ThreadSanitizer: data race
    // CHECK:   Read of size 8
    // CHECK:     #0 {{.*}}xpc-concurrent-queue-race.mm:[[@LINE-3]]
    // CHECK:   Previous write of size 8
    // CHECK:     #0 {{.*}}xpc-concurrent-queue-race.mm:[[@LINE-33]]
    // CHECK: Location is global 'global'
  });

  xpc_connection_cancel(client);
  xpc_connection_cancel(listener);
  xpc_release(client);
  xpc_release(listener);
  dispatch_release(concurrent);
  fprintf(stderr, "Done: %ld\n", seen);
  // CHECK: Done: 1
  return 0;
}
