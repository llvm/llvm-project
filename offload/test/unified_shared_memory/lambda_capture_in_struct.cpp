// RUN: %libomptarget-compilexx-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

// A closure held inside a structure, rather than mapped directly.
//
// This does not use the path that attaches a lambda capture: mapping the
// structure, or a member referring to the closure, produces an ordinary attach
// entry for the captured pointer, which is handled with every other attachment
// rather than as the closure's own capture. So the capture inside the structure
// is left alone even where the captured pointer's pointee is device-bound.
//
// Both forms are covered, since they reach it differently: a structure holding
// the closure by value, and one holding a reference to it.

#include <cstdio>
#include <omp.h>

#pragma omp requires unified_shared_memory

int arr[10];

int main() {
  for (int i = 0; i < 10; ++i)
    arr[i] = i + 1;

  int *p = &arr[0];

  auto lambda = [&p]() { return p[0]; };

  struct ByValue {
    decltype(lambda) fn;
    int tag;
  };
  struct ByReference {
    decltype(lambda) &fn;
  };

  ByValue by_value{lambda, 7};
  ByReference by_reference{lambda};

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

  void *value_capture_before = *reinterpret_cast<void **>(&by_value.fn);
  int from_value = -1;

#pragma omp target map(to : by_value) map(alloc : p) map(alloc : p[0 : 0])     \
    map(from : from_value)
  {
    from_value = by_value.fn();
  }

  // CHECK: by value: capture intact, read 1
  std::printf("by value: capture %s, read %d\n",
              value_capture_before == *reinterpret_cast<void **>(&by_value.fn)
                  ? "intact"
                  : "overwritten",
              from_value);

  void *ref_capture_before = *reinterpret_cast<void **>(&lambda);
  int from_reference = -1;

#pragma omp target map(to : by_reference.fn) map(alloc : p)                    \
    map(alloc : p[0 : 0]) map(from : from_reference)
  {
    from_reference = by_reference.fn();
  }

  // CHECK: by reference: capture intact, read 1
  std::printf("by reference: capture %s, read %d\n",
              ref_capture_before == *reinterpret_cast<void **>(&lambda)
                  ? "intact"
                  : "overwritten",
              from_reference);

  // CHECK: Done!
  std::printf("Done!\n");
  return 0;
}
