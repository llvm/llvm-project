// A race report clears its granule, whichever thread raises it. When another
// thread's report falls between a write and a later write the first one
// dominates, the first write's record is gone, and only the later write's own
// check stores this thread's write again. Dominance-based elimination must keep
// that check, or a later race on the location goes unreported.
//
// t1 writes x, then waits; t2 writes x, which reports t2 against t1 and clears
// the granule; t1 writes x again and lets t4 write x, which must report t4
// against t1. The order is fixed by values each thread observes; the flags are
// read or written without instrumentation on one side, so only x is reported.
// Control: without t2, t4 races with t1's first write.
//
// RUN: %clang_tsan -O1 %s -o %t
// RUN: %clang_tsan -O1 %s -o %t.nodom -mllvm -tsan-omit-by-dominance=0
// RUN: not %run %t 2>&1 | FileCheck %s --check-prefix=TWO
// RUN: not %run %t.nodom 2>&1 | FileCheck %s --check-prefix=TWO
// RUN: not %run %t no-t2 2>&1 | FileCheck %s --check-prefix=CTL
// RUN: not %run %t.nodom no-t2 2>&1 | FileCheck %s --check-prefix=CTL
// Both writes keep their checks; the read after them, which the first write
// dominates on a synchronization-free path, does not.
// RUN: %clang_tsan -O1 %s -S -emit-llvm -o - | FileCheck %s --check-prefix=IR

#include "test.h"
#include <string.h>

int x; // not static: a write-only global would be deleted by GlobalOpt
static int stage, go;
static volatile int va = 1, vb = 2;
static invisible_barrier_t b14;

// The other side of each flag, with no check and no record.
__attribute__((no_sanitize("thread"), noinline)) static int peek(int *p) {
  return *(volatile int *)p;
}
__attribute__((no_sanitize("thread"), noinline)) static void poke(int *p) {
  *(volatile int *)p = 1;
}

// IR-LABEL: define {{.*}}@t1_cover(
// IR:         call void @__tsan_write4(ptr @x)
// IR:         call void @__tsan_write4(ptr @x)
// IR-NOT:     call void @__tsan_read4(ptr @x)
// IR:         ret ptr null
__attribute__((noinline)) static void *t1_cover(void *arg) {
  *(volatile int *)&x = va;
  stage = 1;
  while (!*(volatile int *)&go) {
  }
  *(volatile int *)&x = vb;
  (void)*(volatile int *)&x;
  barrier_wait(&b14);
  return NULL;
}

static void *t2_racer(void *arg) {
  while (!peek(&stage)) {
  }
  x = 5;
  poke(&go);
  return NULL;
}

static void *t4_later(void *arg) {
  barrier_wait(&b14);
  x = 4;
  return NULL;
}

int main(int argc, char **argv) {
  int with_t2 = !(argc > 1 && !strcmp(argv[1], "no-t2"));
  barrier_init(&b14, 2);
  if (!with_t2)
    poke(&go);
  pthread_t a, b, c;
  pthread_create(&a, NULL, t1_cover, NULL);
  if (with_t2)
    pthread_create(&b, NULL, t2_racer, NULL);
  pthread_create(&c, NULL, t4_later, NULL);
  pthread_join(a, NULL);
  if (with_t2)
    pthread_join(b, NULL);
  pthread_join(c, NULL);
  fprintf(stderr, "DONE\n");
  return 0;
}

// TWO:      WARNING: ThreadSanitizer: data race
// TWO-NEXT:   Write of size 4 at {{.*}} by thread
// TWO-NEXT:     #0 t2_racer
// TWO:        Previous write of size 4
// TWO-NEXT:     #0 t1_cover
// TWO:      WARNING: ThreadSanitizer: data race
// TWO-NEXT:   Write of size 4 at {{.*}} by thread
// TWO-NEXT:     #0 t4_later
// TWO:        Previous write of size 4
// TWO-NEXT:     #0 t1_cover
// TWO-NOT:  WARNING: ThreadSanitizer
// TWO:      DONE
// TWO:      ThreadSanitizer: reported 2 warnings

// CTL:      WARNING: ThreadSanitizer: data race
// CTL-NEXT:   Write of size 4 at {{.*}} by thread
// CTL-NEXT:     #0 t4_later
// CTL:        Previous write of size 4
// CTL-NEXT:     #0 t1_cover
// CTL-NOT:  WARNING: ThreadSanitizer
// CTL:      DONE
// CTL:      ThreadSanitizer: reported 1 warnings
