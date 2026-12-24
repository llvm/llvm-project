// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_LOCK_MAPPED_HOST_BUFFERS=mandatory \
// RUN:   %libomptarget-run-generic | %fcheck-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

#include <assert.h>
#include <omp.h>
#include <stdio.h>

#pragma omp requires unified_shared_memory

int a[10];
int *p = a;

int main(void) {
#pragma omp target
  {
  }
  int dev = omp_get_default_device();
  int *original = p;
#pragma omp target enter data map(alloc : p)
#pragma omp target data map(close, to : p[0 : 10]) use_device_ptr(p)
  {
    assert(p == omp_get_mapped_ptr(original, dev));
    assert(p == original);
  }
  assert(!omp_get_mapped_ptr(a, dev));
#pragma omp target exit data map(delete : p)
  assert(!omp_get_mapped_ptr(&p, dev));
#pragma omp target data map(close, alloc : a)
  {
    assert(omp_get_mapped_ptr(a, dev) != a);
  }
  assert(!omp_get_mapped_ptr(a, dev));
  // CHECK: release registration balanced
  puts("release registration balanced");
}
