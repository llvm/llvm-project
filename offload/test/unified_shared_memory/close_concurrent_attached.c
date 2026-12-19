// RUN: %libomptarget-compile-generic -pthread
// RUN: %libomptarget-run-generic | %fcheck-generic
// CHECK: COMPLETED WITHOUT DEADLOCK
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu, {{.*windows.*}}

// Direct ABI: q1 -> z1 and q2 -> z2 are already attached.
// Each worker updates its own q and supplies an unrelated link.

#include <omp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#pragma omp requires unified_shared_memory

extern void __tgt_target_data_begin_mapper(void *, int64_t, int32_t, void **,
                                           void **, int64_t *, int64_t *,
                                           void **, void **);
extern void __tgt_target_data_end_mapper(void *, int64_t, int32_t, void **,
                                         void **, int64_t *, int64_t *, void **,
                                         void **);

static int z1[4], z2[4], x1[4], x2[4];
static int *q1 = z1, *q2 = z2, *p1 = x1, *p2 = x2;
static pthread_barrier_t bar;

static void *worker(void *arg) {
  int id = *(int *)arg;
  int dev = omp_get_default_device();
  enum { TO = 1, ALWAYS = 4, CLOSE = 0x400, ATTACH = 0x4000 };

  for (int iter = 0; iter < 5000; ++iter) {
    pthread_barrier_wait(&bar);
    if (id == 0) {
      void *bases[] = {&q1, &p1};
      void *begins[] = {&q1, x1};
      int64_t sizes[] = {sizeof(q1), sizeof(p1)};
      int64_t types[] = {TO | ALWAYS | CLOSE, ATTACH};
      __tgt_target_data_begin_mapper(NULL, dev, 2, bases, begins, sizes, types,
                                     NULL, NULL);
      __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                   NULL, NULL);
    } else {
      void *bases[] = {&q2, &p2};
      void *begins[] = {&q2, x2};
      int64_t sizes[] = {sizeof(q2), sizeof(p2)};
      int64_t types[] = {TO | ALWAYS | CLOSE, ATTACH};
      __tgt_target_data_begin_mapper(NULL, dev, 2, bases, begins, sizes, types,
                                     NULL, NULL);
      __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                   NULL, NULL);
    }
  }
  return NULL;
}

int main(void) {
#pragma omp target
  {
  }
  int dev = omp_get_default_device();
  enum { TO = 1, CLOSE = 0x400, ATTACH = 0x4000 };
  void *b1[] = {&q1, z1, &q1};
  void *g1[] = {&q1, z1, z1};
  int64_t s1[] = {sizeof(q1), sizeof(z1), sizeof(q1)};
  int64_t t1[] = {TO | CLOSE, TO | CLOSE, ATTACH};
  __tgt_target_data_begin_mapper(NULL, dev, 3, b1, g1, s1, t1, NULL, NULL);

  void *b2[] = {&q2, z2, &q2};
  void *g2[] = {&q2, z2, z2};
  int64_t s2[] = {sizeof(q2), sizeof(z2), sizeof(q2)};
  int64_t t2[] = {TO | CLOSE, TO | CLOSE, ATTACH};
  __tgt_target_data_begin_mapper(NULL, dev, 3, b2, g2, s2, t2, NULL, NULL);

  pthread_barrier_init(&bar, NULL, 2);
  pthread_t th0, th1;
  int id0 = 0, id1 = 1;
  pthread_create(&th0, NULL, worker, &id0);
  pthread_create(&th1, NULL, worker, &id1);
  pthread_join(th0, NULL);
  pthread_join(th1, NULL);
  printf("COMPLETED WITHOUT DEADLOCK\n");
  return 0;
}
