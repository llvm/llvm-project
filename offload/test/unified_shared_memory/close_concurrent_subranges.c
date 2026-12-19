// RUN: %libomptarget-compile-generic -pthread
// RUN: %libomptarget-run-generic | %fcheck-generic
// CHECK: COMPLETED WITHOUT DEADLOCK
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu, {{.*windows.*}}

// Direct ABI: two existing device arrays, disjoint subranges.
// worker 0: buf1[0:10] -> buf2[0:10]
// worker 1: buf2[50:10] -> buf1[50:10]

#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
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

static int buf1[100], buf2[100];
static int x1[4], x2[4];
static int *p1 = x1, *p2 = x2;
static pthread_barrier_t bar;

static void *worker(void *arg) {
  int id = *(int *)arg;
  int dev = omp_get_default_device();
  enum { TO = 1, ALWAYS = 4, CLOSE = 0x400, ATTACH = 0x4000 };

  for (int iter = 0; iter < 5000; ++iter) {
    pthread_barrier_wait(&bar);
    if (id == 0) {
      void *bases[] = {&buf1[0], &buf2[0], &p1};
      void *begins[] = {&buf1[0], &buf2[0], x1};
      int64_t sizes[] = {10 * sizeof(int), 10 * sizeof(int), sizeof(p1)};
      int64_t types[] = {TO | ALWAYS | CLOSE, TO | ALWAYS | CLOSE, ATTACH};
      __tgt_target_data_begin_mapper(NULL, dev, 3, bases, begins, sizes, types,
                                     NULL, NULL);
      __tgt_target_data_end_mapper(NULL, dev, 2, bases, begins, sizes, types,
                                   NULL, NULL);
    } else {
      void *bases[] = {&buf2[50], &buf1[50], &p2};
      void *begins[] = {&buf2[50], &buf1[50], x2};
      int64_t sizes[] = {10 * sizeof(int), 10 * sizeof(int), sizeof(p2)};
      int64_t types[] = {TO | ALWAYS | CLOSE, TO | ALWAYS | CLOSE, ATTACH};
      __tgt_target_data_begin_mapper(NULL, dev, 3, bases, begins, sizes, types,
                                     NULL, NULL);
      __tgt_target_data_end_mapper(NULL, dev, 2, bases, begins, sizes, types,
                                   NULL, NULL);
    }
  }
  return NULL;
}

int main(void) {
#pragma omp target
  {
  }
#pragma omp target enter data map(close, to : buf1[0 : 100], buf2[0 : 100])
  pthread_barrier_init(&bar, NULL, 2);
  pthread_t t0, t1;
  int id0 = 0, id1 = 1;
  pthread_create(&t0, NULL, worker, &id0);
  pthread_create(&t1, NULL, worker, &id1);
  pthread_join(t0, NULL);
  pthread_join(t1, NULL);
  printf("COMPLETED WITHOUT DEADLOCK\n");
  return 0;
}
