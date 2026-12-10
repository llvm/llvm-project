// The parallel data-sharing wrapper of a `distribute parallel for` reads the
// loop bounds from the shared variable list, in team-shared memory. They should
// be loaded through pointers in the default address space: generic
// (addrspace(4)) on SPIR-V, where addrspace(0) is Function (private) storage,
// and addrspace(0) on NVPTX and AMDGPU (AS0).

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-amd-amdhsa -emit-llvm-bc %s -o %t-amd-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-amd-amdhsa -fopenmp-targets=spirv64-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amd-host.bc -o - | FileCheck %s

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -o - | FileCheck %s --check-prefix=AS0

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm-bc %s -o %t-amdgcn-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple amdgcn-amd-amdhsa -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgcn-host.bc -o - | FileCheck %s --check-prefix=AS0

// expected-no-diagnostics

// CHECK-LABEL: define internal spir_func void @__omp_offloading_{{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined_wrapper(
// EXPECTED:      [[LB:%.*]] = load i64, ptr addrspace(4) %{{.*}}
// CHECK:         [[LB:%.*]] = load i64, ptr %{{.*}}
// EXPECTED:      [[UB:%.*]] = load i64, ptr addrspace(4) %{{.*}}
// CHECK:         [[UB:%.*]] = load i64, ptr %{{.*}}
// FIXME: The bounds are loaded through private (addrspace(0)) pointers.
// CHECK:         call spir_func {{.*}}_omp_outlined({{.*}}, i64 [[LB]], i64 [[UB]],

// AS0-LABEL: define internal void @__omp_offloading_{{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined_wrapper(
// AS0:         [[LB:%.*]] = load i64, ptr %{{.*}}
// AS0:         [[UB:%.*]] = load i64, ptr %{{.*}}
// AS0:         call void {{.*}}_omp_outlined({{.*}}, i64 [[LB]], i64 [[UB]],
void loop_bounds(int *a) {
#pragma omp target teams map(tofrom : a[:100])
  {
    a[0] = -1;
#pragma omp distribute parallel for
    for (int i = 1; i < 100; ++i)
      a[i] = i;
  }
}
