// RUN: %clang_cc1 -triple riscv64 -target-feature +f -target-feature +v -fsyntax-only -verify %s
// REQUIRES: riscv-registered-target

#include <riscv_vector.h>

void test_builtin_elementwise_min_maximumnum_rvv(vfloat32m1_t x) {
  x = __builtin_elementwise_minimumnum(x, x);
  // expected-error@-1 {{1st argument must be a scalar or vector of floating-point types}}
  x = __builtin_elementwise_maximumnum(x, x);
  // expected-error@-1 {{1st argument must be a scalar or vector of floating-point types}}
}
