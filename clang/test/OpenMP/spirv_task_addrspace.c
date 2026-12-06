// Check that pointers to task descriptors and to globalized variables are kept
// in the default address space on SPIR-V, where address space 0 is private
// memory rather than generic.

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// expected-no-diagnostics

void use(int *);

void foo(void) {
#pragma omp target
  {
    int x = 0;
#pragma omp task shared(x)
    use(&x);

#pragma omp taskloop
    for (int i = 0; i < 4; ++i)
      use(&i);
  }
}

// CHECK-LABEL: define weak_odr protected spir_kernel void @__omp_offloading_{{.*}}_foo_l
// CHECK: [[X:%x]] = call {{.*}}ptr addrspace(4) @__kmpc_alloc_shared(
// CHECK-NOT: addrspacecast ptr addrspace(4) [[X]] to ptr{{$}}
// CHECK: [[TASK:%.*]] = call {{.*}}ptr addrspace(4) @__kmpc_omp_task_alloc(
// CHECK-NOT: addrspacecast ptr addrspace(4) [[TASK]] to ptr{{$}}
// CHECK: getelementptr inbounds nuw %struct.kmp_task_t_with_privates, ptr addrspace(4) [[TASK]], i32 0, i32 0
// CHECK: call {{.*}}i32 @__kmpc_omp_task(ptr addrspace(4) {{.*}}, i32 {{.*}}, ptr addrspace(4) [[TASK]])
// CHECK: [[TASKLOOP:%.*]] = call {{.*}}ptr addrspace(4) @__kmpc_omp_task_alloc(
// CHECK-NOT: addrspacecast ptr addrspace(4) [[TASKLOOP]] to ptr{{$}}
// CHECK: call {{.*}}void @__kmpc_taskloop(ptr addrspace(4) {{.*}}, i32 {{.*}}, ptr addrspace(4) [[TASKLOOP]], i32 1, ptr addrspace(4) {{%.*}}, ptr addrspace(4) {{%.*}},
