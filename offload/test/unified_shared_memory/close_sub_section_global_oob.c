// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-fail-generic 2>&1 | %fcheck-generic

// A close mapping of a sub-section, where the region then touches storage that
// lies inside the enclosing mapping but outside the close sub-section.
//
// The close mapping allocates for its own sub-section, so the access outside it
// resolves against that allocation and runs past its end.
//
// FIXME: the allocation is overrun, which corrupts the heap and aborts the
// program before it can print anything. A later change in this series makes the
// close mapping reuse the enclosing mapping, after which the access is in range
// and the EXPECTED line below is what is printed.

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

#pragma omp begin declare target
double base[10] = {0};
#pragma omp end declare target

int main() {
  // Printed and flushed before the mapping, so the check does not depend on
  // whatever the C library prints when it detects the overrun.
  fprintf(stderr, "before the close mapping\n");

// close on sub-section base[2:8]; access to base[1] is outside the close
// buffer
#pragma omp target map(close, alloc : base[2 : 8])
  {
    base[1] = 99.0;
  }
#pragma omp target update from(base)
  // EXPECTED: base[1] = 99.000000 (expected 99.0)
  // CHECK: before the close mapping
  // CHECK-NOT: base[1] =
  printf("base[1] = %f (expected 99.0)\n", base[1]);
  return 0;
}