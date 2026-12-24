// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

// A close mapping of a sub-section, where the region then touches storage that
// lies inside the enclosing mapping but outside the close sub-section.
//
// The close mapping allocates for its own sub-section, so the access outside it
// resolves against that allocation and runs past its end.
//
// The close mapping reuses the enclosing mapping, so that access is in range and
// the value is written where the enclosing mapping copies it back from.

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

  // Printed and flushed before the mappings, so the check does not depend on
  // whatever the C library prints when it detects the overrun.
  fprintf(stderr, "before the close mapping\n");

#pragma omp target data map(from : base[0 : 10])
  {
// close on sub-section base[2:8]; access to base[1] is outside the close
// buffer
#pragma omp target map(close, alloc : base[2 : 8])
    {
      base[1] = 99.0;
    }
  }
  // CHECK: before the close mapping
  // CHECK: base[1] = 99.000000 (expected 99.0)
  printf("base[1] = %f (expected 99.0)\n", base[1]);
  return 0;
}