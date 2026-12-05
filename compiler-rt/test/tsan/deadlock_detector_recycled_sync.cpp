// Test that freeing a heap block containing a mutex without explicitly
// destroying the mutex removes its node from the deadlock detector graph
// when the SyncVar is reset.

// RUN: %clangxx_tsan -O1 %s -o %t
// RUN: %env_tsan_opts=detect_deadlocks=1 %run %t 2>&1 | FileCheck %s --implicit-check-not='ThreadSanitizer'

#include "test.h"

static void lock(void *m) {
  __tsan_mutex_pre_lock(m, 0);
  __tsan_mutex_post_lock(m, 0, 0);
}

static void unlock(void *m) {
  __tsan_mutex_pre_unlock(m, 0);
  __tsan_mutex_post_unlock(m, 0);
}

int main() {
  fprintf(stderr, "Starting.\n");

  alignas(8) char a = 0, c = 0;
  void *b = malloc(64);

  // Record edges: A -> B and B -> C.
  lock(&a);
  lock(b);
  unlock(b);
  unlock(&a);

  lock(b);
  lock(&c);
  unlock(&c);
  unlock(b);

  // Free `b` without calling __tsan_mutex_destroy(b).
  free(b);

  // Because `b` was freed, A -> B -> C must no longer form a cycle with C -> A.
  lock(&c);
  lock(&a);
  unlock(&a);
  unlock(&c);

  fprintf(stderr, "Done.\n");
  return 0;
}

// CHECK: Starting.
// CHECK: Done.
