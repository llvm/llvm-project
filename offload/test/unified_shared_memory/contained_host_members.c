// RUN: %libomptarget-compile-run-and-check-generic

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
struct S {
  int *p;
  int tag;
};

int main(void) {
#pragma omp target
  {
  }
  int dev = omp_get_default_device();
  struct S s = {a, 99};
#pragma omp target data map(tofrom : s)
  {
#pragma omp target data map(tofrom : s.p, s.tag)
    {
      assert(omp_get_mapped_ptr(&s, dev) == &s);
      assert(omp_get_mapped_ptr(&s.p, dev) == &s.p);
      assert(omp_get_mapped_ptr(&s.tag, dev) == &s.tag);
      s.tag = 101;
    }
    assert(s.p == a && s.tag == 101);
    assert(omp_get_mapped_ptr(&s, dev) == &s);
  }
  assert(!omp_get_mapped_ptr(&s, dev));

  int *device_a = (int *)omp_target_alloc(sizeof(a), dev);
  assert(device_a);
  assert(!omp_target_associate_ptr(a, device_a, sizeof(a), 0, dev));
  s.tag = 99;
  int got = -1;
#pragma omp target map(to : s) map(to : s.p) map(alloc : s.p[0 : 0])           \
    map(from : got)
  {
    got = s.tag;
  }
  assert(got == 99 && s.tag == 99 && s.p == a);
  assert(!omp_get_mapped_ptr(&s, dev));
  assert(!omp_target_disassociate_ptr(a, dev));
  omp_target_free(device_a, dev);

  // CHECK: contained members valid, tag=99
  printf("contained members valid, tag=%d\n", got);
}
