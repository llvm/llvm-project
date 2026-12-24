// RUN: %libomptarget-compile-run-and-check-generic
// REQUIRES: unified_shared_memory
// UNSUPPORTED: apu
// CHECK: x=11 p_is_a=1 y_clobbered=0

#include <stdio.h>
#include <string.h>
#pragma omp requires unified_shared_memory
struct S {
  int *p;
  int x;
  int y[64];
};
int main() {
  int a[4] = {1, 2, 3, 4};
  struct S s;
  s.p = a;
  s.x = 0;
  for (int i = 0; i < 64; ++i)
    s.y[i] = 42;
#pragma omp target enter data map(close, to : a)
  // Whole-entry promotion preserves y, which the kernel does not modify.
#pragma omp target map(from : s) map(tofrom : s.p[0 : 4])
  {
    s.x = s.p[0] + 10;
  }
  int bad = 0;
  for (int i = 0; i < 64; ++i)
    bad += s.y[i] != 42;
  printf("x=%d p_is_a=%d y_clobbered=%d\n", s.x, s.p == a, bad);
#pragma omp target exit data map(delete : a)
  return s.x != 11 || s.p != a || bad;
}
