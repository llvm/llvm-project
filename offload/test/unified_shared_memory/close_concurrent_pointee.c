// RUN: %libomptarget-compile-generic -pthread
// RUN: %libomptarget-run-generic | %fcheck-generic
// CHECK: COMPLETED WITHOUT FAILURE
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu, {{.*windows.*}}

// Direct ABI: one worker repeatedly maps a close pointee.
// The other maps its parent and then attaches the pointer member.

#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

#pragma omp requires unified_shared_memory

extern void __tgt_target_data_begin_mapper(void *, int64_t, int32_t, void **,
                                           void **, int64_t *, int64_t *,
                                           void **, void **);
extern void __tgt_target_data_end_mapper(void *, int64_t, int32_t, void **,
                                         void **, int64_t *, int64_t *, void **,
                                         void **);

struct S {
  int *p;
  int pad[64];
};

static int a[16];
static struct S s;
static atomic_int stop = 0;

static void *thread_a(void *unused) {
  int dev = omp_get_default_device();
  enum { TO = 1, CLOSE = 0x400 };
  void *bases[] = {a};
  void *begins[] = {a};
  int64_t sizes[] = {sizeof(a)};
  int64_t types[] = {TO | CLOSE};
  while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
    __tgt_target_data_begin_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                   NULL, NULL);
    __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                 NULL, NULL);
  }
  return NULL;
}

int main(void) {
#pragma omp target
  {
  }
  int dev = omp_get_default_device();
  s.p = a;
  pthread_t th;
  pthread_create(&th, NULL, thread_a, NULL);

  enum { TO = 1, ATTACH = 0x4000 };
  void *bases[] = {&s, &s.p};
  void *begins[] = {&s, a};
  int64_t sizes[] = {sizeof(s), sizeof(s.p)};
  int64_t types[] = {TO, ATTACH};
  for (int iter = 0; iter < 50000; ++iter) {
    __tgt_target_data_begin_mapper(NULL, dev, 2, bases, begins, sizes, types,
                                   NULL, NULL);
    __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                 NULL, NULL);
  }
  atomic_store_explicit(&stop, 1, memory_order_relaxed);
  pthread_join(th, NULL);
  printf("COMPLETED WITHOUT FAILURE\n");
  return 0;
}
