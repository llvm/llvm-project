// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -Wno-c23-extensions -Wno-c++26-extensions -emit-llvm -o - %s | FileCheck %s

// See https://github.com/llvm/llvm-project/issues/255266.

// CHECK: @global = global [2 x { double, double }] [{ double, double } { double 4.700000e+01, double 0.000000e+00 }, { double, double } { double 4.700000e+01, double 0.000000e+00 }]
_Complex double global[] = {
#embed __FILE__ limit(2)
};

// CHECK-LABEL: define {{.*}} @_Z9new_arrayv(
// CHECK: call {{.*}} ptr @_Znam(i64 noundef 32)
// CHECK: store double 4.700000e+01
// CHECK: store double 0.000000e+00
// CHECK: store double 4.700000e+01
// CHECK: store double 0.000000e+00
// CHECK: ret ptr
_Complex double *new_array() {
  return new _Complex double[]{
#embed __FILE__ limit(2)
  };
}
