// Dominance-based elimination must not let an access that spans two shadow
// cells cover a later read. The runtime checks a 16-byte access cell by cell
// and returns at the first cell that reports a race, so the second cell is
// neither checked nor updated. A later read of the same location must then
// keep its own check, or a race on the second cell goes unreported.
//
// t3 writes the high half, t2 writes the low half, then t1 writes all 16
// bytes and reads them back. The write reports the race with t2 on the low
// cell and stops there; the read must still report the race with t3 on the
// high cell. The order is fixed by barriers TSan does not see.
//
// RUN: %clang_tsan -O1 %s -o %t
// RUN: %clang_tsan -O1 %s -o %t.nodom -mllvm -tsan-omit-by-dominance=0
// RUN: %deflake %run %t 2>&1 | FileCheck %s
// RUN: %deflake %run %t.nodom 2>&1 | FileCheck %s
// RUN: %clang_tsan -O1 %s -S -emit-llvm -o - | FileCheck %s --check-prefix=IR

#include "test.h"
#include <stdint.h>

__int128 g __attribute__((aligned(16)));
static volatile uint64_t v = 1;
static invisible_barrier_t b32, b21;

// Both 16-byte accesses keep their checks. They are volatile so that -O1
// keeps both; without -tsan-distinguish-volatile they are instrumented as
// plain accesses.
// IR-LABEL: define {{.*}}@write_then_read(
// IR:         call void @__tsan_write16(ptr @g)
// IR:         call void @__tsan_read16(ptr @g)
// IR:         ret
__attribute__((noinline)) static __int128 write_then_read(void) {
  *(volatile __int128 *)&g = v;    // first cell races with t2 and stops
  return *(volatile __int128 *)&g; // must check the second cell
}

static void *t3_high(void *arg) {
  ((volatile uint64_t *)&g)[1] = 3;
  barrier_wait(&b32);
  return NULL;
}

static void *t2_low(void *arg) {
  barrier_wait(&b32);
  ((volatile uint64_t *)&g)[0] = 2;
  barrier_wait(&b21);
  return NULL;
}

static void *t1_both(void *arg) {
  barrier_wait(&b21);
  return (void *)(intptr_t)write_then_read();
}

int main() {
  barrier_init(&b32, 2);
  barrier_init(&b21, 2);
  pthread_t t1, t2, t3;
  pthread_create(&t3, NULL, t3_high, NULL);
  pthread_create(&t2, NULL, t2_low, NULL);
  pthread_create(&t1, NULL, t1_both, NULL);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);
  pthread_join(t3, NULL);
  fprintf(stderr, "DONE\n");
  return 0;
}

// The first report is the race with t2 on the low cell, the second the race
// with t3 on the high cell. The runtime reports each cell of a 16-byte access
// as an 8-byte access.
// CHECK:      WARNING: ThreadSanitizer: data race
// CHECK:        Write of size 8 at {{.*}} by thread T{{[0-9]+}}
// CHECK:        Previous write of size 8 at {{.*}} by thread T{{[0-9]+}}
// CHECK-NEXT:     #0 t2_low
// CHECK:      WARNING: ThreadSanitizer: data race
// CHECK:        Read of size 8 at {{.*}} by thread T{{[0-9]+}}
// CHECK:        Previous write of size 8 at {{.*}} by thread T{{[0-9]+}}
// CHECK-NEXT:     #0 t3_high
// CHECK:      DONE
// CHECK: ThreadSanitizer: reported 2 warnings
