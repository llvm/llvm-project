// RUN: %clang_analyze_cc1 -analyzer-checker=core,cplusplus.InnerPointer \
// RUN:   -analyzer-config c++-container-inlining=true \
// RUN:   -analyzer-config suppress-c++-stdlib=false \
// RUN:   -DSTD_VECTOR_INLINE_GROWTH %s -verify

#include "Inputs/system-header-simulator-cxx.h"

// expected-no-diagnostics

// The inlined 'operator[]' returns a pointer based on the buffer symbol, which
// 'push_back' keeps when it does not reallocate.
int fresh_access_after_growth() {
  std::vector<int> v(1);
  int *p = &v[0];
  v.push_back(1);
  return v[0]; // no-warning: was reported inside 'operator[]'
}
