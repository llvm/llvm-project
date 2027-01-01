// RUN: %clang_analyze_cc1 -verify %s \
// RUN:   -analyzer-checker=core,cplusplus.NewDelete,cplusplus.NewDeleteLeaks \
// RUN:   -analyzer-config c++-container-inlining=true

#include "Inputs/system-header-builtin-allocator.h"

int reserve_reallocates() { // GH254770
  std::vector<int> v;
  v.push_back(17);
  int *stale = &v[0];
  v.reserve(v.capacity() + 1);
  return *stale; // expected-warning{{Use of memory after it is released}}
}

int no_reallocation() {
  std::vector<int> v;
  v.reserve(2);
  v.push_back(1);
  int *p = &v[0];
  v.push_back(2);
  return *p; // no-warning
}
