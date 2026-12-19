// RUN: %libomptarget-compile-generic -pthread
// RUN: %libomptarget-run-generic 0 | %fcheck-generic
// RUN: %libomptarget-run-generic 1 | %fcheck-generic
// RUN: %libomptarget-run-generic 2 | %fcheck-generic --check-prefix=HELD
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu, {{.*windows.*}}

// A close pointee created by a construct is looked up by another thread before
// the construct settles its attachment. The device binding that thread saw
// must not change, so the pointer's parent takes device storage instead of the
// pointee giving its allocation up.
//
// main thread: map s, close a -> mapper gate -> settle s.p -> a
// observer:                       omp_get_mapped_ptr(a)     (mode 0)
//                                 map(present: a), kept,
//                                 then omp_get_mapped_ptr(a) (mode 1)
//                                 map(present: a), kept     (mode 2)

#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#pragma omp requires unified_shared_memory

extern void __tgt_target_data_begin_mapper(void *, int64_t, int32_t, void **,
                                           void **, int64_t *, int64_t *,
                                           void **, void **);
extern void __tgt_target_data_end_mapper(void *, int64_t, int32_t, void **,
                                         void **, int64_t *, int64_t *, void **,
                                         void **);
struct storage {
  int *p;
  int tag;
};
static struct storage s;
static int a[8];
static atomic_int go, done;
static int dev, mode;
static void *seen;

static void *observer(void *ignored) {
  while (!atomic_load_explicit(&go, memory_order_acquire))
    sched_yield();
  if (mode >= 1) {
    void *bases[] = {a};
    void *begins[] = {a};
    int64_t sizes[] = {sizeof(a)};
    int64_t types[] = {0x1000};
    __tgt_target_data_begin_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                   NULL, NULL);
  }
  if (mode <= 1)
    seen = omp_get_mapped_ptr(a, dev);
  atomic_store_explicit(&done, 1, memory_order_release);
  return NULL;
}

static void gate(void *handle, void *base, void *begin, int64_t size,
                 int64_t type, void *name) {
  atomic_store_explicit(&go, 1, memory_order_release);
  while (!atomic_load_explicit(&done, memory_order_acquire))
    sched_yield();
}

int main(int argc, char **argv) {
#pragma omp target
  {
  }
  dev = omp_get_default_device();
  mode = argc > 1 ? atoi(argv[1]) : 0;
  s = (struct storage){a, 99};
  pthread_t thread;
  if (pthread_create(&thread, NULL, observer, NULL))
    return 3;
  int dummy = 0;
  void *bases[] = {&s, a, &dummy, &s.p};
  void *begins[] = {&s, a, &dummy, a};
  int64_t sizes[] = {sizeof(s), sizeof(a), sizeof(dummy), sizeof(s.p)};
  int64_t types[] = {1, 0x401, 0, 0x4004};
  void *mappers[] = {NULL, NULL, (void *)gate, NULL};
  __tgt_target_data_begin_mapper(NULL, dev, 4, bases, begins, sizes, types,
                                 NULL, mappers);
  pthread_join(thread, NULL);

  // CHECK: pointee: observed=device now=device stable=1
  // HELD: pointee: now=device
  void *now = omp_get_mapped_ptr(a, dev);
  if (mode <= 1)
    printf("pointee: observed=%s now=%s stable=%d\n",
           seen == a ? "host" : "device", now == a ? "host" : "device",
           seen == now);
  else
    printf("pointee: now=%s\n", now == a ? "host" : "device");

  // CHECK: parent: device host_p_intact=1
  // HELD: parent: device host_p_intact=1
  printf("parent: %s host_p_intact=%d\n",
         omp_get_mapped_ptr(&s, dev) == &s ? "host" : "device", s.p == a);
  return 0;
}
