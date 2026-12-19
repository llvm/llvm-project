// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic --check-prefix=MAP
// RUN: %libomptarget-run-generic 1 | %fcheck-generic --check-prefix=READ
// MAP: DONE mode=0
// READ: nested_read=1223 (expected 1223)
// READ: DONE mode=1
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu

// Direct ABI: initial close TO -> mapper -> nested construct.
// mode 0: nested close mapping; mode 1: read the initial TO data.

#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma omp requires unified_shared_memory

extern void __tgt_target_data_begin_mapper(void *, int64_t, int32_t, void **,
                                           void **, int64_t *, int64_t *,
                                           void **, void **);
extern void __tgt_target_data_end_mapper(void *, int64_t, int32_t, void **,
                                         void **, int64_t *, int64_t *, void **,
                                         void **);

static int a[1024], b[16];
static int mode = 0;

static void reentrant_mapper(void *handle, void *base, void *begin,
                             int64_t size, int64_t type, void *name) {
  int dev = omp_get_default_device();
  if (mode == 0) {
    int *pb = b;
    void *nb[] = {b, &pb};
    void *ng[] = {b, b};
    int64_t ns[] = {sizeof(b), sizeof(pb)};
    int64_t nt[] = {0x401, 0x4000};
    __tgt_target_data_begin_mapper(NULL, dev, 2, nb, ng, ns, nt, NULL, NULL);
    __tgt_target_data_end_mapper(NULL, dev, 1, nb, ng, ns, nt, NULL, NULL);
  } else if (mode == 1) {
    int val = 0;
#pragma omp target map(alloc : a[0 : 1024]) map(from : val)
    {
      val = a[0] + a[1023];
    }
    printf("nested_read=%d (expected %d)\n", val, a[0] + a[1023]);
  }
}

int main(int argc, char **argv) {
  mode = argc > 1 ? atoi(argv[1]) : 0;
#pragma omp target
  {
  }
  int dev = omp_get_default_device(), initial = omp_get_initial_device();
  for (int i = 0; i < 1024; ++i)
    a[i] = 100 + i;
  void *seed = omp_target_alloc(sizeof(a), dev);
  unsigned char poison[sizeof(a)];
  memset(poison, 0xA5, sizeof(poison));
  omp_target_memcpy(seed, poison, sizeof(poison), 0, 0, dev, initial);
  omp_target_free(seed, dev);

  int dummy = 0;
  void *bases[] = {a, &dummy};
  void *begins[] = {a, &dummy};
  int64_t sizes[] = {sizeof(a), sizeof(dummy)};
  int64_t types[] = {0x401, 0};
  void *mappers[] = {NULL, (void *)reentrant_mapper};
  __tgt_target_data_begin_mapper(NULL, dev, 2, bases, begins, sizes, types,
                                 NULL, mappers);
  __tgt_target_data_end_mapper(NULL, dev, 1, bases, begins, sizes, types, NULL,
                               NULL);
  printf("DONE mode=%d\n", mode);
  return 0;
}
