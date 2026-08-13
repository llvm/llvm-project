// RUN: %libomptarget-compile-generic -fopenmp-version=61
// RUN: %libomptarget-run-generic | %fcheck-generic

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
struct S {
  int pad;
  int *p;
  int tag;
};
#pragma omp declare mapper(promote : struct S m) map(to : m)                   \
    map(alloc : m.p[0 : 0])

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
#pragma omp target data map(close, to : p[2 : 4]) use_device_ptr(p)
  {
    assert(p + 2 == omp_get_mapped_ptr(original + 2, dev));
    assert(p == original);
  }
#pragma omp target exit data map(delete : p)

  int *device_a = (int *)omp_target_alloc(sizeof(a), dev);
  assert(device_a);
  assert(!omp_target_associate_ptr(a, device_a, sizeof(a), 0, dev));
  int *q = a;
  void *host_q = &q;
#pragma omp target data map(alloc : q) map(alloc : q[0 : 0]) use_device_addr(q)
  {
    void *mapped = omp_get_mapped_ptr(host_q, dev);
    assert(mapped != host_q);
    assert(&q == mapped);
  }
  assert(q == a && !omp_get_mapped_ptr(host_q, dev));

  struct S s = {11, a, 99};
  void *host_s = &s;
  void *host_sp = &s.p;
  int **sp = &s.p;
#pragma omp target data map(to : s) map(alloc : s.p[0 : 0])                    \
    use_device_addr(sp[0])
  {
    char *mapped = (char *)omp_get_mapped_ptr(host_s, dev);
    assert(mapped != host_s);
    assert(&sp[0] == omp_get_mapped_ptr(host_sp, dev));
    assert((char *)&sp[0] - mapped == (char *)host_sp - (char *)host_s);
  }
  assert(s.p == a && s.tag == 99 && !omp_get_mapped_ptr(host_s, dev));
  struct S mapped_s = {22, a, 101};
  void *host_mapped_s = &mapped_s;
#pragma omp target data map(mapper(promote), to : mapped_s)                    \
    use_device_addr(mapped_s)
  {
    void *mapped = omp_get_mapped_ptr(host_mapped_s, dev);
    assert(mapped != host_mapped_s);
    assert(&mapped_s == mapped);
  }
  assert(mapped_s.p == a && mapped_s.tag == 101);
  assert(!omp_get_mapped_ptr(host_mapped_s, dev));
  assert(!omp_target_disassociate_ptr(a, dev));
  omp_target_free(device_a, dev);
  int untouched[10];
  int *r = untouched;
#pragma omp target data use_device_ptr(fb_nullify : r)
  {
    assert(!r);
  }
  assert(r == untouched);
#pragma omp target data use_device_ptr(fb_preserve : r)
  {
    assert(r == untouched);
  }
  // CHECK: returned pointers use settled storage
  puts("returned pointers use settled storage");
}
