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

int main(void) {
#pragma omp target
  {
  }
  int a[10] = {0};
  int dev = omp_get_default_device();
  int *device_a = (int *)omp_target_alloc(sizeof(a), dev);
  assert(device_a);
  assert(!omp_target_associate_ptr(a, device_a, sizeof(a), 0, dev));
  struct U {
    int *p;
    int pad[8];
  } u = {a, {0}};
  for (int i = 0; i < 3; ++i) {
#pragma omp target data map(alloc : u.p) map(alloc : u.p[0 : 0])
    {
      assert(omp_get_mapped_ptr(&u.p, dev) != &u.p);
      assert(u.p == a);
    }
    assert(!omp_get_mapped_ptr(&u.p, dev));
#pragma omp target data map(close, alloc : u)
    {
      assert(omp_get_mapped_ptr(&u, dev) != &u);
    }
    assert(!omp_get_mapped_ptr(&u, dev));
  }
  assert(!omp_target_disassociate_ptr(a, dev));
  omp_target_free(device_a, dev);
  // CHECK: upgrade registration balanced
  puts("upgrade registration balanced");
}
