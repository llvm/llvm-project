// RUN: %libomptarget-compile-generic -pthread
// RUN: %not --crash %libomptarget-run-generic 0 2>&1 | %fcheck-generic --check-prefix=REJECT
// RUN: %not --crash %libomptarget-run-generic 1 2>&1 | %fcheck-generic --check-prefix=REJECT
// RUN: %not --crash %libomptarget-run-generic 2 2>&1 | %fcheck-generic --check-prefix=REJECT
// RUN: %not --crash %libomptarget-run-generic 3 2>&1 | %fcheck-generic --check-prefix=REJECT
// RUN: %not --crash %libomptarget-run-generic 4 2>&1 | %fcheck-generic --check-prefix=REJECT
// RUN: %not --crash %libomptarget-run-generic 5 2>&1 | %fcheck-generic --check-prefix=REJECT
// RUN: %libomptarget-run-generic 0 fresh | %fcheck-generic --check-prefix=RELEASE
// RUN: %libomptarget-run-generic 1 fresh | %fcheck-generic --check-prefix=RELEASE
// RUN: %libomptarget-run-generic 2 fresh | %fcheck-generic --check-prefix=RELEASE
// RUN: %libomptarget-run-generic 3 fresh | %fcheck-generic --check-prefix=RELEASE
// RUN: %libomptarget-run-generic 4 fresh | %fcheck-generic --check-prefix=RELEASE
// RUN: %libomptarget-run-generic 5 fresh | %fcheck-generic --check-prefix=RELEASE
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu, {{.*windows.*}}
// REJECT: observed_host=1
// REJECT: neither can be changed
// RELEASE: observed_host=1
// RELEASE: stable_host=1 values_valid=1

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
static atomic_int go, done;
static int dev, mode, saw_host;

// Direct ABI: whole parent -> mapper gate -> attachment.
// observer: query parent / interior / present / nested construct -> gate
// settle: observed parent + old device pointee -> incompatible bindings
//         observed parent + fresh pointee      -> release pointee
static void *observer(void *ignored) {
  while (!atomic_load_explicit(&go, memory_order_acquire))
    sched_yield();
  if (mode == 0)
    saw_host = omp_get_mapped_ptr(&s, dev) == &s;
  else if (mode == 1)
    saw_host = omp_get_mapped_ptr(&s.tag, dev) == &s.tag;
  else if (mode == 2)
    saw_host = omp_target_is_present(&s, dev);
  else if (mode == 3) {
    void *bases[] = {&s};
    void *begins[] = {&s};
    int64_t sizes[] = {sizeof(s)};
    int64_t types[] = {0};
    __tgt_target_data_begin_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                   NULL, NULL);
    __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types,
                                 NULL, NULL);
    saw_host = 1;
  } else if (mode == 4) {
    saw_host = omp_target_associate_ptr(&s, &s, sizeof(s), 0, dev) == 0;
  } else {
    saw_host = omp_target_disassociate_ptr(&s, dev) != 0;
  }
  atomic_store_explicit(&done, 1, memory_order_release);
  return NULL;
}

static void gate(void *handle, void *base, void *begin, int64_t size,
                 int64_t type, void *name) {
  atomic_store_explicit(&go, 1, memory_order_release);
  while (!atomic_load_explicit(&done, memory_order_acquire))
    sched_yield();
  printf("observed_host=%d\n", saw_host);
  fflush(stdout);
}

int main(int argc, char **argv) {
#pragma omp target
  {
  }
  dev = omp_get_default_device();
  mode = argc > 1 ? atoi(argv[1]) : 0;
  int fresh = argc > 2;
  int initial = omp_get_initial_device();
  int a[8] = {0};
  s = (struct storage){a, 99};
  void *da = NULL;
  if (!fresh) {
    da = omp_target_alloc(sizeof(a), dev);
    if (!da || omp_target_associate_ptr(a, da, sizeof(a), 0, dev))
      return 2;
  }
  pthread_t thread;
  if (pthread_create(&thread, NULL, observer, NULL))
    return 3;
  int dummy = 0;
  void *bases[] = {&s, a, &dummy, &s.p};
  void *begins[] = {&s, a, &dummy, a};
  int64_t sizes[] = {sizeof(s), fresh ? sizeof(a) : 0, sizeof(dummy),
                     sizeof(s.p)};
  int64_t types[] = {1, fresh ? 0x401 : 0, 0, 0x4004};
  void *mappers[] = {NULL, NULL, (void *)gate, NULL};
  __tgt_target_data_begin_mapper(NULL, dev, 4, bases, begins, sizes, types,
                                 NULL, mappers);
  pthread_join(thread, NULL);
  void *mapped = omp_get_mapped_ptr(&s, dev);
  struct storage observed = {0};
  if (!mapped ||
      omp_target_memcpy(&observed, mapped, sizeof(s), 0, 0, initial, dev))
    return 4;
  int stable = mapped == &s;
  int valid = observed.p == a && observed.tag == 99 && s.p == a;
  printf("stable_host=%d values_valid=%d\n", stable, valid);
  if (!fresh) {
    printf("unexpected promotion returned\n");
    return 0;
  }
  __tgt_target_data_end_mapper(NULL, dev, 2, bases, begins, sizes, types, NULL,
                               NULL);
  return !(saw_host && stable && valid);
}
