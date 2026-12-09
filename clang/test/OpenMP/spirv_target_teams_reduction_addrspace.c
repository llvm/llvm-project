// Test that target teams reduction codegen handles address space casts correctly.

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// expected-no-diagnostics

// Verify the kernel is generated.
// CHECK: define weak_odr protected spir_kernel void @__omp_offloading_{{.*}}_main_{{.*}}

// Verify __kmpc_alloc_shared is called for reduction variable.
// The return type should be ptr addrspace(4) (generic pointer).
// CHECK: call spir_func align 8 addrspace(9) ptr addrspace(4) @__kmpc_alloc_shared(i64 4)

// Verify the reduction runtime function is called, between the list<->global
// copies.
// EXPECTED: call spir_func addrspace(9) void @_omp_reduction_list_to_global_copy_func(
// CHECK:    call addrspace(9) void @_omp_reduction_list_to_global_copy_func(
// CHECK:    call spir_func addrspace(9) i32 @__kmpc_gpu_xteam_reduce_nowait(
// EXPECTED: call spir_func addrspace(9) void @_omp_reduction_global_to_list_copy_func(
// CHECK:    call addrspace(9) void @_omp_reduction_global_to_list_copy_func(
// FIXME: The list<->global copies are called with the C calling convention.

// Verify __kmpc_free_shared is called.
// CHECK: call spir_func addrspace(9) void @__kmpc_free_shared(ptr addrspace(4)

// Verify the reduction helper functions are generated.
// CHECK: define internal spir_func void @{{.*}}reduction{{.*}}func
// CHECK: define internal spir_func void @{{.*}}shuffle_and_reduce_func
// CHECK: define internal spir_func void @{{.*}}inter_warp_copy_func
// EXPECTED: define internal spir_func void @_omp_reduction_list_to_global_copy_func(
// CHECK:    define internal void @_omp_reduction_list_to_global_copy_func(
// EXPECTED: define internal spir_func void @_omp_reduction_global_to_list_copy_func(
// CHECK:    define internal void @_omp_reduction_global_to_list_copy_func(
// EXPECTED: define internal spir_func void @_omp_reduction_global_to_list_reduce_func(
// CHECK:    define internal void @_omp_reduction_global_to_list_reduce_func(
// FIXME: The list<->global helpers use the C calling convention, but the
// device runtime calls them through spir_func function pointers.

int main() {
  int x = 0;

  #pragma omp target teams num_teams(2) reduction(+ : x)
  {
    x += 2;
  }

  return x;
}
