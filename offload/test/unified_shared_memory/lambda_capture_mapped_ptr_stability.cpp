// RUN: %libomptarget-compilexx-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

// The device address of a mapped list item must not change while it is mapped, so
// attaching a lambda capture must not move the closure it lives in.
//
// A program can obtain that address with omp_get_mapped_ptr, and can also hold it
// from use_device_ptr or use_device_addr, or have passed it to a device already.
// Attaching the capture assigns a value inside the closure; it must not decide to
// give the closure different storage in order to do so.
//
// The closure and the captured pointer are given static storage duration on
// purpose. A local would have its mapping removed when the construct ends, so a
// query afterwards would report no mapping at all rather than a stable one, and
// would say nothing about what happened during the construct.

#include <cstdio>
#include <omp.h>

#pragma omp requires unified_shared_memory

int arr[10];
int *p = &arr[0];

// Reads the global rather than capturing it, so that the closure is mapped in its
// own right and the query below is about the closure's storage.
static auto lambda = []() { return p[0]; };

int main() {
  for (int i = 0; i < 10; ++i)
    arr[i] = i + 1;

  // The unified_shared_memory requirement is registered when a device image is
  // loaded, so the program needs a target region for it to take effect.
#pragma omp target
  {
  }

  int dev = omp_get_default_device();

  int *arr_device = (int *)omp_target_alloc(sizeof(int) * 10, dev);
  if (!arr_device) {
    std::printf("omp_target_alloc failed\n");
    return 1;
  }
  if (omp_target_associate_ptr(&arr[0], arr_device, sizeof(int) * 10, 0, dev)) {
    std::printf("omp_target_associate_ptr failed\n");
    return 1;
  }

  // The closure gets device storage of its own here, so it has a device address
  // the program can obtain.
#pragma omp target enter data map(close, to : lambda)

  void *lambda_before = omp_get_mapped_ptr(&lambda, dev);

  // Mapping the pointer whose pointee is device-bound is what prescribes an
  // attachment, and so is what could move storage around.
#pragma omp target enter data map(alloc : p) map(alloc : p[0 : 0])

  void *lambda_after = omp_get_mapped_ptr(&lambda, dev);

  // CHECK: device address of the closure is stable: yes
  std::printf("device address of the closure is stable: %s\n",
              lambda_before == lambda_after ? "yes" : "no");

  // CHECK: Done!
  std::printf("Done!\n");
  return 0;
}
