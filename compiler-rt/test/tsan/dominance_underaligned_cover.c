// Dominance-based elimination must not let an access cover a later one that
// may reach a shadow cell the first does not. An access whose IR alignment
// over-claims is checked by the runtime as aligned, within its first cell,
// while a later under-aligned access to the same address is checked with the
// unaligned entry point, which also checks the next cell.
//
// t1 writes 4 bytes at offset 6 through an int pointer (the IR claims 4-byte
// alignment), then reads them back through a packed struct (alignment 1).
// t2 has written bytes 8 and 9, in the next cell, without synchronization.
// Only the read reaches that cell, so it must keep its check and report the
// race. The order is fixed by a barrier TSan does not see.
//
// RUN: %clang_tsan -O1 %s -o %t
// RUN: %clang_tsan -O1 %s -o %t.nodom -mllvm -tsan-omit-by-dominance=0
// RUN: %deflake %run %t 2>&1 | FileCheck %s
// RUN: %deflake %run %t.nodom 2>&1 | FileCheck %s
// RUN: %clang_tsan -O1 %s -S -emit-llvm -o - | FileCheck %s --check-prefix=IR

#include "test.h"
#include <stdint.h>

struct __attribute__((packed)) Packed {
  int x;
};

static char buf[16] __attribute__((aligned(8)));
static invisible_barrier_t b21;

// IR-LABEL: define {{.*}}@write_then_read(
// IR:         call void @__tsan_write4(
// IR:         call void @__tsan_unaligned_read4(
// IR:         ret i32
__attribute__((noinline)) static int write_then_read(int *p) {
  *(volatile int *)p = 1;                  // checks offsets 6 and 7 only
  return ((volatile struct Packed *)p)->x; // must check 8 and 9 too
}

static void *t2_next_cell(void *arg) {
  *(volatile uint16_t *)(buf + 8) = 2;
  barrier_wait(&b21);
  return NULL;
}

static void *t1_both(void *arg) {
  barrier_wait(&b21);
  return (void *)(intptr_t)write_then_read((int *)(buf + 6));
}

int main() {
  barrier_init(&b21, 2);
  pthread_t t1, t2;
  pthread_create(&t2, NULL, t2_next_cell, NULL);
  pthread_create(&t1, NULL, t1_both, NULL);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);
  fprintf(stderr, "DONE\n");
  return 0;
}

// CHECK:      WARNING: ThreadSanitizer: data race
// CHECK:        Read of size 2 at {{.*}} by thread T{{[0-9]+}}
// CHECK-NEXT:     #0 write_then_read
// CHECK:        Previous write of size 2 at {{.*}} by thread T{{[0-9]+}}
// CHECK-NEXT:     #0 t2_next_cell
// CHECK:      DONE
// CHECK: ThreadSanitizer: reported 1 warnings
