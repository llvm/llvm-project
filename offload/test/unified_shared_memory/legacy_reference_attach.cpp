// RUN: %libomptarget-compilexx-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

#include <cassert>
#include <cstdio>
#include <omp.h>

#pragma omp requires unified_shared_memory

int a[10];
int *p = a;
struct S {
  int *&ref;
  int tag;
};

int main() {
#pragma omp target
  {
  }
  int dev = omp_get_default_device();
  int host = omp_get_initial_device();
  int *device_a = static_cast<int *>(omp_target_alloc(sizeof(a), dev));
  assert(device_a);
  assert(!omp_target_associate_ptr(a, device_a, sizeof(a), 0, dev));

#pragma omp target enter data map(alloc : p) map(alloc : p[0 : 0])
  S s{p, 99};
  void *before = &s.ref;
#pragma omp target data map(alloc : s.ref)
  {
    assert(before == static_cast<void *>(&s.ref));
    void *mapped_s = omp_get_mapped_ptr(&s, dev);
    void *mapped_p = omp_get_mapped_ptr(&p, dev);
    assert(mapped_s && mapped_s != &s);
    assert(mapped_p && mapped_p != &p);
    void *device_ref = nullptr;
    assert(!omp_target_memcpy(&device_ref, mapped_s, sizeof(device_ref), 0, 0,
                              host, dev));
    assert(device_ref == mapped_p);
    assert(s.tag == 99 && p == a);
  }
  assert(!omp_get_mapped_ptr(&s, dev));
#pragma omp target exit data map(delete : p)
  assert(!omp_get_mapped_ptr(&p, dev));

  S existing{p, 99};
  void *device_p = omp_target_alloc(sizeof(p), dev);
  void *device_s = omp_target_alloc(sizeof(existing), dev);
  assert(device_p && device_s);
  assert(!omp_target_associate_ptr(&p, device_p, sizeof(p), 0, dev));
  assert(
      !omp_target_associate_ptr(&existing, device_s, sizeof(existing), 0, dev));
  assert(!omp_target_memcpy(device_s, &existing, sizeof(existing), 0, 0, dev,
                            host));
#pragma omp target data map(alloc : existing.ref)
  {
    void *device_ref = nullptr;
    assert(!omp_target_memcpy(&device_ref, device_s, sizeof(device_ref), 0, 0,
                              host, dev));
    assert(device_ref == device_p);
    assert(&existing.ref == &p && p == a && existing.tag == 99);
  }
  assert(!omp_target_disassociate_ptr(&existing, dev));
  assert(!omp_target_disassociate_ptr(&p, dev));
  omp_target_free(device_s, dev);
  omp_target_free(device_p, dev);
  assert(!omp_target_disassociate_ptr(a, dev));
  omp_target_free(device_a, dev);

  // CHECK: reference intact, device attachment valid
  std::printf("reference intact, device attachment valid\n");
}
