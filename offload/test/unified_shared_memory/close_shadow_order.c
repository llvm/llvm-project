// RUN: %libomptarget-compile-run-and-check-generic
// CHECK: CLOBBERED=0
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu

// Direct ABI: attach two full descriptors in reverse address order.
// Repeated whole-object TO preserves their device pointer/metadata.

#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#pragma omp requires unified_shared_memory

extern void __tgt_target_data_begin_mapper(void *, int64_t, int32_t, void **,
                                           void **, int64_t *, int64_t *,
                                           void **, void **);
extern void __tgt_target_data_end_mapper(void *, int64_t, int32_t, void **,
                                         void **, int64_t *, int64_t *, void **,
                                         void **);

struct descriptor {
  void *p;
  uintptr_t metadata;
};
struct storage {
  int prefix;
  struct descriptor first;
  int middle;
  struct descriptor second;
  int suffix;
};

static void empty_mapper(void *handle, void *base, void *begin, int64_t size,
                         int64_t type, void *name) {}

int main(void) {
#pragma omp target
  {
  }
  int dev = omp_get_default_device(), initial = omp_get_initial_device();
  int a[8] = {0}, b[8] = {0};
  void *da = omp_target_alloc(sizeof(a), dev);
  void *db = omp_target_alloc(sizeof(b), dev);
  if (!da || !db || omp_target_associate_ptr(a, da, sizeof(a), 0, dev) ||
      omp_target_associate_ptr(b, db, sizeof(b), 0, dev))
    return 1;
  struct storage s = {11, {a, 700}, 22, {b, 800}, 33};
  void *bases[] = {&s, &s.second, &s.first};
  void *begins[] = {&s, b, a};
  int64_t sizes[] = {sizeof(s), sizeof(s.second), sizeof(s.first)};
  int64_t types[] = {0x401, 0x4004, 0x4004};
  __tgt_target_data_begin_mapper(NULL, dev, 3, bases, begins, sizes, types,
                                 NULL, NULL);
  void *mapped = omp_get_mapped_ptr(&s, dev);
  if (!mapped)
    return 2;

  s.prefix = 111;
  s.middle = 222;
  s.suffix = 333;
  s.first.metadata = 1700;
  s.second.metadata = 1800;
  int dummy = 0;
  void *copy_bases[] = {&s, &dummy};
  void *copy_begins[] = {&s, &dummy};
  int64_t copy_sizes[] = {sizeof(s), sizeof(dummy)};
  int64_t copy_types[] = {0x405, 0};
  void *mappers[] = {NULL, (void *)empty_mapper};
  __tgt_target_data_begin_mapper(NULL, dev, 2, copy_bases, copy_begins,
                                 copy_sizes, copy_types, NULL, mappers);
  struct storage observed;
  if (omp_target_memcpy(&observed, mapped, sizeof(s), 0, 0, initial, dev))
    return 3;
  printf("first.p=%p (da=%p, host_a=%p) first.meta=%lu (expected 700)\n",
         observed.first.p, da, (void *)a,
         (unsigned long)observed.first.metadata);
  printf("second.p=%p (db=%p, host_b=%p) second.meta=%lu (expected 800)\n",
         observed.second.p, db, (void *)b,
         (unsigned long)observed.second.metadata);
  printf("prefix=%d middle=%d suffix=%d\n", observed.prefix, observed.middle,
         observed.suffix);
  int clobbered = (observed.first.p != da) || (observed.first.metadata != 700);
  printf("CLOBBERED=%d\n", clobbered);
  __tgt_target_data_end_mapper(NULL, dev, 1, copy_bases, copy_begins,
                               copy_sizes, copy_types, NULL, NULL);
  __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types, NULL,
                               NULL);
  omp_target_disassociate_ptr(a, dev);
  omp_target_disassociate_ptr(b, dev);
  omp_target_free(da, dev);
  omp_target_free(db, dev);
  return clobbered;
}
