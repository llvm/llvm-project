// Dominance-based elimination must keep the check of a write that another
// write dominates. When a check reports a race, the runtime does not store the
// reporting access, and later reads of the granule skip their check; a later
// write is still checked and stored. If the dominated write had no check, a
// race reported at the dominating write would leave no record of this thread's
// write, and a later race with a third thread's write would go unreported.
//
// t3 writes the location; t1 writes it twice (cover, then the dominated write);
// t2 writes it last. The order is fixed by a barrier TSan does not see.
//
// RUN: %clang_tsan -O1 %s -o %t
// RUN: %clang_tsan -O1 %s -o %t.nodom -mllvm -tsan-omit-by-dominance=0
// RUN: not %run %t basic 2>&1 | FileCheck %s --check-prefix=BASIC
// RUN: not %run %t.nodom basic 2>&1 | FileCheck %s --check-prefix=BASIC
// RUN: not %run %t ctl 2>&1 | FileCheck %s --check-prefix=CTL
// RUN: not %run %t.nodom ctl 2>&1 | FileCheck %s --check-prefix=CTL
// RUN: not %run %t silent 2>&1 | FileCheck %s --check-prefix=SILENT
// RUN: not %run %t.nodom silent 2>&1 | FileCheck %s --check-prefix=SILENT
// RUN: not %run %t size 2>&1 | FileCheck %s --check-prefix=SIZE
// RUN: not %run %t.nodom size 2>&1 | FileCheck %s --check-prefix=SIZE
// The elimination runs here: each cover function keeps both writes and loses
// the read that follows them.
// RUN: %clang_tsan -O1 %s -S -emit-llvm -o %t.ll
// RUN: FileCheck %s --check-prefix=IR4 < %t.ll
// RUN: FileCheck %s --check-prefix=IRP < %t.ll
// RUN: FileCheck %s --check-prefix=IR8 < %t.ll

#include "test.h"
#include <stdint.h>
#include <string.h>

int x, y; // not static: a write-only global would be deleted by GlobalOpt
union {
  uint64_t q;
  uint32_t w;
} u;
static volatile int va = 1, vb = 2;
static invisible_barrier_t b31, b31y, b31x, b12;
static const char *mode = "basic";
static int is(const char *m) { return !strcmp(mode, m); }

// The writes and the read are volatile so that -O1 neither merges nor deletes
// them; without -tsan-distinguish-volatile they are instrumented as plain
// accesses.
// IR4-LABEL: define {{.*}}@cover4(
// IR4:         call void @__tsan_write4(ptr @x)
// IR4:         call void @__tsan_write4(ptr @x)
// IR4-NOT:     call void @__tsan_read4(ptr @x)
// IR4:         ret void
__attribute__((noinline)) static void cover4(void) {
  *(volatile int *)&x = va; // the cover; its check reports first
  *(volatile int *)&x = vb; // dominated by the cover
  (void)*(volatile int *)&x;
}
// IRP-LABEL: define {{.*}}@cover4p(
// IRP:         call void @__tsan_write4(ptr
// IRP:         call void @__tsan_write4(ptr
// IRP-NOT:     call void @__tsan_read4(ptr
// IRP:         ret void
__attribute__((noinline)) static void cover4p(int *p) {
  *(volatile int *)p = va;
  *(volatile int *)p = vb;
  (void)*(volatile int *)p;
}
// IR8-LABEL: define {{.*}}@cover8(
// IR8:         call void @__tsan_write8(ptr @u)
// IR8:         call void @__tsan_write4(ptr @u)
// IR8-NOT:     call void @__tsan_read4(ptr @u)
// IR8:         ret void
__attribute__((noinline)) static void cover8(void) {
  *(volatile uint64_t *)&u.q = va; // 8 bytes
  *(volatile uint32_t *)&u.w = vb; // 4 bytes at the same address
  (void)*(volatile uint32_t *)&u.w;
}

// silent: one store site and one call site for both objects, so the two cover
// races have equal stack pairs and the second is suppressed as a duplicate.
// The runtime clears the granule before it decides that, so x is left with no
// record either way. The opaque bound keeps -O1 from unrolling the loops.
static int *const objs[2] = {&y, &x};
static invisible_barrier_t *const b3[2] = {&b31y, &b31x};
static volatile int nobj = 2;

static void *t3_first(void *arg) {
  if (is("silent")) {
    for (int i = 0; i < nobj; i++) {
      *objs[i] = 3;
      barrier_wait(b3[i]);
    }
  } else if (is("size")) {
    *(volatile uint32_t *)&u.w = 3;
    barrier_wait(&b31);
  } else {
    x = 3;
    barrier_wait(&b31);
  }
  return NULL;
}

static void *t1_cover(void *arg) {
  if (is("silent")) {
    for (int i = 0; i < nobj; i++) {
      barrier_wait(b3[i]);
      cover4p(objs[i]);
    }
  } else if (is("size")) {
    barrier_wait(&b31);
    cover8();
  } else {
    if (!is("ctl"))
      barrier_wait(&b31);
    cover4();
  }
  barrier_wait(&b12);
  return NULL;
}

static void *t2_later(void *arg) {
  barrier_wait(&b12);
  if (is("size"))
    *(volatile uint32_t *)&u.w = 4;
  else
    x = 4;
  return NULL;
}

int main(int argc, char **argv) {
  if (argc > 1)
    mode = argv[1];
  barrier_init(&b31, 2);
  barrier_init(&b31y, 2);
  barrier_init(&b31x, 2);
  barrier_init(&b12, 2);
  int with_t3 = !is("ctl");
  pthread_t a, b, c;
  if (with_t3)
    pthread_create(&a, NULL, t3_first, NULL);
  pthread_create(&b, NULL, t1_cover, NULL);
  pthread_create(&c, NULL, t2_later, NULL);
  if (with_t3)
    pthread_join(a, NULL);
  pthread_join(b, NULL);
  pthread_join(c, NULL);
  fprintf(stderr, "DONE\n");
  return 0;
}

// BASIC:      WARNING: ThreadSanitizer: data race
// BASIC-NEXT:   Write of size 4 at {{.*}} by thread
// BASIC-NEXT:     #0 cover4
// BASIC:        Previous write of size 4
// BASIC-NEXT:     #0 t3_first
// BASIC:      WARNING: ThreadSanitizer: data race
// BASIC-NEXT:   Write of size 4 at {{.*}} by thread
// BASIC-NEXT:     #0 t2_later
// BASIC:        Previous write of size 4
// BASIC-NEXT:     #0 cover4
// BASIC-NOT:  WARNING: ThreadSanitizer
// BASIC:      DONE
// BASIC:      ThreadSanitizer: reported 2 warnings

// Control: with no earlier report, t2 races with the cover's record.
// CTL:      WARNING: ThreadSanitizer: data race
// CTL-NEXT:   Write of size 4 at {{.*}} by thread
// CTL-NEXT:     #0 t2_later
// CTL:        Previous write of size 4
// CTL-NEXT:     #0 cover4
// CTL-NOT:  WARNING: ThreadSanitizer
// CTL:      DONE
// CTL:      ThreadSanitizer: reported 1 warnings

// SILENT:      WARNING: ThreadSanitizer: data race
// SILENT-NEXT:   Write of size 4 at {{.*}} by thread
// SILENT-NEXT:     #0 cover4p
// SILENT:        Previous write of size 4
// SILENT-NEXT:     #0 t3_first
// SILENT:      WARNING: ThreadSanitizer: data race
// SILENT-NEXT:   Write of size 4 at {{.*}} by thread
// SILENT-NEXT:     #0 t2_later
// SILENT:        Previous write of size 4
// SILENT-NEXT:     #0 cover4p
// SILENT-NOT:  WARNING: ThreadSanitizer
// SILENT:      DONE
// SILENT:      ThreadSanitizer: reported 2 warnings

// SIZE:      WARNING: ThreadSanitizer: data race
// SIZE-NEXT:   Write of size 8 at {{.*}} by thread
// SIZE-NEXT:     #0 cover8
// SIZE:        Previous write of size 4
// SIZE-NEXT:     #0 t3_first
// SIZE:      WARNING: ThreadSanitizer: data race
// SIZE-NEXT:   Write of size 4 at {{.*}} by thread
// SIZE-NEXT:     #0 t2_later
// SIZE:        Previous write of size 4
// SIZE-NEXT:     #0 cover8
// SIZE-NOT:  WARNING: ThreadSanitizer
// SIZE:      DONE
// SIZE:      ThreadSanitizer: reported 2 warnings
