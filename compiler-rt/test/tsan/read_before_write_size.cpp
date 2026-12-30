// RUN: %clangxx_tsan -O1 %s -o %t && not %run %t 2>&1 | FileCheck %s

// Update() reads 8 bytes and then writes the low 4 of them. The write does not
// check bytes 4..7, so the read keeps its own check and the race with the write
// of byte 4 in Writer() is reported.

#include "test.h"
#include <stdint.h>
#include <string.h>

alignas(8) char buf[8];

__attribute__((noinline)) void Update() {
  uint64_t v;
  memcpy(&v, buf, 8);
  uint32_t lo = (uint32_t)v + 1;
  memcpy(buf, &lo, 4);
}

void *Writer(void *arg) {
  buf[4] = 1;
  barrier_wait(&barrier);
  return 0;
}

int main() {
  barrier_init(&barrier, 2);
  pthread_t t;
  pthread_create(&t, 0, Writer, 0);
  barrier_wait(&barrier);
  Update();
  pthread_join(t, 0);
  fprintf(stderr, "DONE\n");
  return 0;
}

// CHECK: WARNING: ThreadSanitizer: data race
// CHECK:   Read of size 8 at {{.*}} by main thread:
// CHECK:     #0 Update
// CHECK: DONE
