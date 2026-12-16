// RUN: %libomptarget-compile-run-and-check-generic

// Without optimization, the locals are allocated with __kmpc_alloc_shared and
// must not overlap.

#include <stdint.h>
#include <stdio.h>

#pragma omp declare target
__attribute__((noinline)) void inner(char *a, uintptr_t *addr) {
  char b[16];
  addr[0] = (uintptr_t)a;
  addr[1] = (uintptr_t)b;
}
__attribute__((noinline)) void outer(uintptr_t *addr) {
  char a[256];
  inner(a, addr);
}
#pragma omp end declare target

int overlap(uintptr_t *addr) {
  return addr[1] < addr[0] + 256 && addr[0] < addr[1] + 16;
}

int main() {
  uintptr_t addr[2];
#pragma omp target parallel num_threads(1) map(from : addr)
  outer(addr);
  // CHECK: SPMD overlap: 0
  printf("SPMD overlap: %d\n", overlap(addr));

#pragma omp target map(from : addr)
  outer(addr);
  // CHECK: generic overlap: 0
  printf("generic overlap: %d\n", overlap(addr));
  return 0;
}
