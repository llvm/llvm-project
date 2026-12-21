// RUN: %clang_cc1 -fcuda-is-device -triple spirv32 -o - -emit-llvm -x cuda %s | FileCheck %s
// RUN: %clang_cc1 -fcuda-is-device -triple spirv64 -o - -emit-llvm -x cuda %s | FileCheck %s

// Host code may take a kernel's address into an ordinary function pointer.
// For CUDA targeting SPIR-V the kernel calling convention is applied in
// CodeGen (as for HIP), so the kernels are still emitted as SPIR-V kernels.

#define __global__ __attribute__((global))

typedef void (*kernel_ptr)(float *, float);

// CHECK: define {{.*}}spir_kernel void @_Z3fooPff(
__global__ void foo(float *a, float b) { *a = b; }

// CHECK: define {{.*}}spir_kernel void @_Z3barILi2EEvPff(
template <int N> __global__ void bar(float *a, float b) { *a = b * N; }

kernel_ptr pick(int i) {
  kernel_ptr k = foo;
  if (i == 1)
    k = &bar<2>;
  return k;
}