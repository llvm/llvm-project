// REQUIRES: amdgpu-registered-target, nvptx-registered-target

// RUN: %clang_cc1 -fopenmp -triple x86_64-unknown-unknown -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm-bc %s -o %t-amdgcn-host.bc
// RUN: %clang_cc1 -fopenmp -triple amdgcn-amd-amdhsa -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgcn-host.bc -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -triple x86_64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -fopenmp -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -o - | FileCheck %s
// expected-no-diagnostics

// An untied task returns at each task scheduling point and is called again to
// resume, so its local variables are kept in the task rather than on the stack.
// Check that this is also done on the device.

void use(int);

void foo(void) {
#pragma omp target
  {
#pragma omp task untied
    {
      int local = 42;
#pragma omp taskyield
      use(local);
    }
  }
}

// CHECK-LABEL: define internal {{.*}}i32 @"_omp_task_entry$"(
// CHECK-NOT: %local{{.*}} = alloca
// CHECK: [[LOCAL_PTR_ADDR:%.local.ptr.addr[^ ]*]] = alloca ptr
// CHECK-NOT: %local{{.*}} = alloca
// CHECK: [[LOCAL:%.*]] = load ptr, ptr{{( addrspace\(5\))?}} [[LOCAL_PTR_ADDR]]
// CHECK: store i32 42, ptr [[LOCAL]]
// CHECK: call {{.*}}@__kmpc_omp_taskyield(
// CHECK: [[VAL:%.*]] = load i32, ptr [[LOCAL]]
// CHECK-NEXT: call {{.*}}void @use(i32 noundef [[VAL]])
