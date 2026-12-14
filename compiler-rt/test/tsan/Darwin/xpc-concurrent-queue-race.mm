// RUN: %clangxx_tsan %s -o %t
// RUN: %deflake %run %t 2>&1 | FileCheck %s

// UNSUPPORTED: ios

#include <dispatch/dispatch.h>
#include <stdio.h>
#include <unistd.h>
#include <xpc/xpc.h>

long global;
int ran;

int main() {
  dispatch_queue_t cq =
      dispatch_queue_create("xpc.race.concurrent", DISPATCH_QUEUE_CONCURRENT);

  xpc_connection_t listener = xpc_connection_create(NULL, cq);
  xpc_connection_set_event_handler(listener, ^(xpc_object_t peer) {
    if (xpc_get_type(peer) != XPC_TYPE_CONNECTION)
      return;
    xpc_connection_set_target_queue(peer, cq);
    xpc_connection_set_event_handler(peer, ^(xpc_object_t msg) {
      if (xpc_get_type(msg) == XPC_TYPE_DICTIONARY) {
        global = 1;
        __atomic_store_n(&ran, 1, __ATOMIC_RELAXED);
      }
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

  xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
  xpc_dictionary_set_int64(msg, "k", 1);
  xpc_connection_send_message(client, msg);
  xpc_release(msg);

  while (!__atomic_load_n(&ran, __ATOMIC_RELAXED))
    usleep(1000);
  usleep(20000);

  __block long seen = 0;
  dispatch_sync(cq, ^{
    seen = global;
    // CHECK: WARNING: ThreadSanitizer: data race
    // CHECK:   Read of size 8
    // CHECK:     #0 {{.*}}xpc-concurrent-queue-race.mm:[[@LINE-3]]
    // CHECK:   Previous write of size 8
    // CHECK:     #0 {{.*}}xpc-concurrent-queue-race.mm:[[@LINE-32]]
    // CHECK: Location is global 'global'
  });

  xpc_connection_cancel(client);
  xpc_connection_cancel(listener);
  xpc_release(client);
  xpc_release(listener);
  dispatch_release(cq);
  fprintf(stderr, "Done: %ld\n", seen);
  // CHECK: Done: 1
  return 0;
}
