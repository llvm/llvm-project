// RUN: %clang_cc1 %s -fblocks -fclang-abi-compat=12.0 -emit-llvm -o - | FileCheck %s

// CHECK-LABEL: define{{.*}} i32 @_Z12var_templateILi1EE_block_invoke(
// CHECK: call{{.*}} @_ZZ12var_templateILi1EEMUb_ENKUlvE_clEv
template <int I>
auto var_template = ^{
  auto fn = [] { return I; };
  return fn();
};
int use_var_template = var_template<1>();
