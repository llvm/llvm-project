// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic
// RUN: env LIBOMPTARGET_TREAT_ATTACH_AUTO_AS_ALWAYS=1 \
// RUN:   %libomptarget-run-generic | %fcheck-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

#include <assert.h>
#include <omp.h>
#include <stdio.h>

#pragma omp requires unified_shared_memory

static void check_links(void) {
  int a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8};
  struct S {
    int pad;
    int *a;
    int *b;
  } s = {0, a, b};
  int dev = omp_get_default_device();
#pragma omp target data map(tofrom : s, s.a[0 : 4], s.b[0 : 4])
  {
    assert(s.a == a && s.b == b);
    assert(omp_get_mapped_ptr(&s, dev) == &s);
    assert(omp_get_mapped_ptr(a, dev) == a);
    // Host presence -> nested close subsection reuses the outer range.
#pragma omp target data map(close, tofrom : a[1 : 2])
    {
      assert(omp_get_mapped_ptr(a + 1, dev) == a + 1);
#pragma omp target map(tofrom : s, s.a[0 : 4], s.b[0 : 4])
      {
        s.a[1] += s.b[1];
      }
    }
    assert(s.a == a && s.b == b && a[1] == 8);
  }
  assert(!omp_get_mapped_ptr(&s, dev));
  assert(!omp_get_mapped_ptr(a, dev));
}

int main(void) {
  int unrelated[8] = {0};
  int dev = omp_get_default_device();
  for (int i = 0; i < 3; ++i) {
    check_links();
#pragma omp target data map(close, alloc : unrelated)
    {
      assert(omp_get_mapped_ptr(unrelated, dev) != unrelated);
      check_links();
    }
    assert(!omp_get_mapped_ptr(unrelated, dev));
    check_links();
  }
  // CHECK: host links preserved with unrelated device storage
  puts("host links preserved with unrelated device storage");
}
