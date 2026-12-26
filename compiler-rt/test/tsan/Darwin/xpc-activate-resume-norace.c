// This test checks that a happens-before relationship is observed between
// `xpc_connection_activate` or `xpc_connection_resume` and subsequent handler
// executions on that connection. Failing to model this would result in false
// positive data race reports.

// RUN: %clang_tsan %s -o %t
// RUN: %run %t 2>&1 | FileCheck %s --implicit-check-not='ThreadSanitizer'

// UNSUPPORTED: ios

#include <assert.h>
#include <dispatch/dispatch.h>
#include <stdbool.h>
#include <stdio.h>
#include <xpc/xpc.h>

long server_global[2];
long peer_global[2];
long reply_global[2];
long barrier_global[2];
long suspend_global;

static void activate_or_resume(xpc_connection_t conn, bool use_activate) {
  if (use_activate)
    xpc_connection_activate(conn);
  else
    xpc_connection_resume(conn);
}

static void test_initial_activation(int idx, bool use_activate) {
  dispatch_queue_t q =
      dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
  dispatch_semaphore_t done = dispatch_semaphore_create(0);

  xpc_connection_t server = xpc_connection_create(NULL, q);
  xpc_connection_set_event_handler(server, ^(xpc_object_t peer_obj) {
    if (xpc_get_type(peer_obj) != XPC_TYPE_CONNECTION)
      return;
    assert(server_global[idx] == 1);

    xpc_connection_t peer = (xpc_connection_t)peer_obj;
    xpc_connection_set_target_queue(peer, q);
    xpc_connection_set_event_handler(peer, ^(xpc_object_t event) {
      if (xpc_get_type(event) != XPC_TYPE_DICTIONARY)
        return;
      assert(peer_global[idx] == 2);

      xpc_object_t reply = xpc_dictionary_create_reply(event);
      xpc_dictionary_set_int64(reply, "ok", 1);
      xpc_connection_send_message(peer, reply);
      xpc_release(reply);
    });

    peer_global[idx] = 2;
    activate_or_resume(peer, use_activate);
  });

  server_global[idx] = 1;
  activate_or_resume(server, use_activate);

  xpc_endpoint_t endpoint = xpc_endpoint_create(server);
  xpc_connection_t client = xpc_connection_create_from_endpoint(endpoint);
  xpc_connection_set_target_queue(client, q);
  xpc_connection_set_event_handler(client, ^(xpc_object_t event){
                                   });

  xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
  xpc_dictionary_set_string(msg, "hello", "world");
  xpc_connection_send_message_with_reply(client, msg, q, ^(xpc_object_t reply) {
    assert(reply_global[idx] == 3);
    dispatch_semaphore_signal(done);
  });
  xpc_connection_send_barrier(client, ^{
    assert(barrier_global[idx] == 4);
    dispatch_semaphore_signal(done);
  });
  xpc_release(msg);

  reply_global[idx] = 3;
  barrier_global[idx] = 4;
  activate_or_resume(client, use_activate);

  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);

  xpc_connection_cancel(client);
  xpc_connection_cancel(server);
  xpc_release(client);
  xpc_release(endpoint);
  xpc_release(server);
  dispatch_release(done);
}

static void test_suspend_and_resume(void) {
  dispatch_queue_t q =
      dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
  dispatch_semaphore_t done = dispatch_semaphore_create(0);

  xpc_connection_t server = xpc_connection_create(NULL, q);
  xpc_connection_set_event_handler(server, ^(xpc_object_t peer_obj) {
    if (xpc_get_type(peer_obj) != XPC_TYPE_CONNECTION)
      return;

    xpc_connection_t peer = (xpc_connection_t)peer_obj;
    xpc_connection_set_target_queue(peer, q);
    xpc_connection_set_event_handler(peer, ^(xpc_object_t event) {
      if (xpc_get_type(event) != XPC_TYPE_DICTIONARY)
        return;

      int64_t seq = xpc_dictionary_get_int64(event, "seq");
      if (seq == 1) {
        xpc_connection_suspend(peer);
        xpc_retain(peer);
        dispatch_async(q, ^{
          suspend_global = 5;
          xpc_connection_resume(peer);
          xpc_release(peer);
        });
      } else if (seq == 2) {
        assert(suspend_global == 5);
        dispatch_semaphore_signal(done);
      }
    });
    xpc_connection_activate(peer);
  });
  xpc_connection_activate(server);

  xpc_endpoint_t endpoint = xpc_endpoint_create(server);
  xpc_connection_t client = xpc_connection_create_from_endpoint(endpoint);
  xpc_connection_set_event_handler(client, ^(xpc_object_t event){
                                   });
  xpc_connection_activate(client);

  for (int64_t seq = 1; seq <= 2; ++seq) {
    xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
    xpc_dictionary_set_int64(msg, "seq", seq);
    xpc_connection_send_message(client, msg);
    xpc_release(msg);
  }

  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);

  xpc_connection_cancel(client);
  xpc_connection_cancel(server);
  xpc_release(client);
  xpc_release(endpoint);
  xpc_release(server);
  dispatch_release(done);
}

int main(void) {
  fprintf(stderr, "Hello world.\n");

  test_initial_activation(0, /*use_activate=*/true);
  test_initial_activation(1, /*use_activate=*/false);
  test_suspend_and_resume();

  fprintf(stderr, "Done.\n");
  return 0;
}

// CHECK: Hello world.
// CHECK: Done.
