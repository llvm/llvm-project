// Check that the call to __kmpc_get_hardware_num_threads_in_block uses the
// runtime calling convention (spir_func) on SPIR-V, matching the device
// runtime's definition. A mismatched convention is UB, and lets the optimizer
// delete the kernel.

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// expected-no-diagnostics

void test(int *c) {
#pragma omp target teams distribute parallel for map(from : c[0 : 1024])
  for (int i = 0; i < 1024; ++i)
    c[i] = i;
}

// CHECK-LABEL: define weak_odr protected spir_kernel void @__omp_offloading_{{.*}}_test_
// CHECK: %nvptx_num_threads = call spir_func addrspace(9) i32 @__kmpc_get_hardware_num_threads_in_block()
// CHECK: declare spir_func i32 @__kmpc_get_hardware_num_threads_in_block() addrspace(9)
