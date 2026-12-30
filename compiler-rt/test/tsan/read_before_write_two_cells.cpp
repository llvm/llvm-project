// RUN: %clangxx_tsan -O1 %s -o %t && not %run %t 2>&1 | FileCheck %s

// Update() reads 16 bytes and then writes them. The check of the write stops at
// the first 8-byte shadow cell that reports a race, here the race with the read
// of bytes 0..7 in Reader(). The read keeps its own check, so its race with the
// write of bytes 8..15 in Writer() is reported too.

#include "test.h"
#include <stdint.h>
#include <string.h>

alignas(16) unsigned __int128 buf;

__attribute__((noinline)) void Update() { buf = buf + 1; }

void *Writer(void *arg) {
  uint64_t v = 1;
  memcpy((char *)&buf + 8, &v, 8);
  barrier_wait(&barrier);
  return 0;
}

void *Reader(void *arg) {
  uint64_t v;
  memcpy(&v, &buf, 8);
  barrier_wait(&barrier);
  return (void *)(uintptr_t)v;
}

int main() {
  barrier_init(&barrier, 3);
  pthread_t w, r;
  pthread_create(&w, 0, Writer, 0);
  pthread_create(&r, 0, Reader, 0);
  barrier_wait(&barrier);
  Update();
  pthread_join(w, 0);
  pthread_join(r, 0);
  fprintf(stderr, "DONE\n");
  return 0;
}

// CHECK: WARNING: ThreadSanitizer: data race
// CHECK:   Read of size 8 at {{.*}} by main thread:
// CHECK:     #0 Update
// CHECK:   Previous write of size 8 at {{.*}} by thread T1:
// CHECK: WARNING: ThreadSanitizer: data race
// CHECK:   Write of size 8 at {{.*}} by main thread:
// CHECK:     #0 Update
// CHECK:   Previous read of size 8 at {{.*}} by thread T2:
// CHECK: DONE
