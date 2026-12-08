// RUN: %clang_cc1 -emit-llvm -o - -O0 -triple spir64-unknown-unknown -cl-std=CL2.0 -fdeclare-opencl-builtins -finclude-default-header %s | FileCheck %s

// Check the global/local fp atomic_fetch_{min,max} overloads are preferred over
// the generic ones.

// CHECK-LABEL: @test_min_max_global
// CHECK: call spir_func float @_Z25atomic_fetch_min_explicitPU3AS1VU7_Atomicff12memory_order(
// CHECK: call spir_func float @_Z25atomic_fetch_max_explicitPU3AS1VU7_Atomicff12memory_order(
// CHECK: call spir_func double @_Z25atomic_fetch_min_explicitPU3AS1VU7_Atomicdd12memory_order(
// CHECK: call spir_func double @_Z25atomic_fetch_max_explicitPU3AS1VU7_Atomicdd12memory_order(
void test_min_max_global(volatile __global atomic_float *f,
                         volatile __global atomic_double *d, float fv,
                         double dv) {
  atomic_fetch_min_explicit(f, fv, memory_order_relaxed);
  atomic_fetch_max_explicit(f, fv, memory_order_relaxed);
  atomic_fetch_min_explicit(d, dv, memory_order_relaxed);
  atomic_fetch_max_explicit(d, dv, memory_order_relaxed);
}

// CHECK-LABEL: @test_min_max_local
// CHECK: call spir_func float @_Z25atomic_fetch_min_explicitPU3AS3VU7_Atomicff12memory_order(
// CHECK: call spir_func double @_Z25atomic_fetch_max_explicitPU3AS3VU7_Atomicdd12memory_order(
void test_min_max_local(volatile __local atomic_float *f,
                        volatile __local atomic_double *d, float fv,
                        double dv) {
  atomic_fetch_min_explicit(f, fv, memory_order_relaxed);
  atomic_fetch_max_explicit(d, dv, memory_order_relaxed);
}
