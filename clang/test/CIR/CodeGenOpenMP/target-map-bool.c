// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// A scalar Boolean has one byte of storage even though its LLVM value is i1.
// CHECK: @.offload_sizes = private unnamed_addr constant [2 x i64] [i64 1, i64 0]
// CHECK-LABEL: define{{.*}} @flip(
// CHECK: call i32 @__tgt_target_kernel
_Bool flip(_Bool value) {
#pragma omp target map(tofrom: value)
  { value = !value; }
  return value;
}
