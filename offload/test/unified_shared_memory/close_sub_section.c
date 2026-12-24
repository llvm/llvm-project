// RUN: %libomptarget-compile-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

#pragma omp requires unified_shared_memory

#include <stdio.h>

int main() {
  double base[10] = {0};

#pragma omp target data map(from : base[0 : 10])
  {
// close range covers base[1] and should properly
// update the budder from the outer mapping.
#pragma omp target map(close, alloc : base[1 : 9])
    {
      base[1] = 99.0;
    }
  }
  // A close mapping of a sub-section of storage that an enclosing construct
  // already mapped should reuse that mapping rather than allocate again, so that
  // the write inside the inner region lands in the storage the outer mapping
  // copies back.
  //
  // FIXME: it allocates a second time instead, so the write goes to that
  // allocation and is lost. The expected value is 99.0, and the reuse entry recorded for a
  // unified-shared-memory mapping, in a later change in this series, makes it
  // reuse the existing mapping.
  // CHECK: base[1] = 0.000000 (expected 99.0)
  printf("base[1] = %f (expected 99.0)\n", base[1]);
  return 0;
}