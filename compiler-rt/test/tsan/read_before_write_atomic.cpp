// RUN: %clangxx_tsan -O1 %s -o %t && not %run %t 2>&1 | FileCheck %s

// The read in Reader() races with the write in Writer(). The acquire load
// between that read and the later write of the same location orders only the
// write, so the read keeps its own check.

#include "test.h"

int x;
int flag;

__attribute__((noinline)) void Reader() {
  int r = x;
  int f = __atomic_load_n(&flag, __ATOMIC_ACQUIRE);
  x = r + f;
}

void *Writer(void *arg) {
  x = 1;
  __atomic_store_n(&flag, 1, __ATOMIC_RELEASE);
  barrier_wait(&barrier);
  return 0;
}

int main() {
  barrier_init(&barrier, 2);
  pthread_t t;
  pthread_create(&t, 0, Writer, 0);
  barrier_wait(&barrier);
  Reader();
  pthread_join(t, 0);
  fprintf(stderr, "DONE\n");
  return 0;
}

// CHECK: WARNING: ThreadSanitizer: data race
// CHECK:   Read of size 4 at {{.*}} by main thread:
// CHECK:     #0 Reader
// CHECK: DONE
