// RUN: %clang_cc1 %s -triple spir -cl-std=CL2.0 -fdeclare-opencl-builtins -finclude-default-header -emit-llvm -o - | FileCheck %s

// Check atomic_store builtin mangling.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// CHECK-LABEL: define {{.*}} @test_atomic_store_half(
// CHECK: call spir_func void @_Z12atomic_storePU3AS4VU7_AtomicDhDh(
// CHECK: call spir_func void @_Z21atomic_store_explicitPU3AS4VU7_AtomicDhDh12memory_order(
void test_atomic_store_half(volatile __generic atomic_half *a, half h) {
  atomic_store(a, h);
  atomic_store_explicit(a, h, memory_order_seq_cst);
}
