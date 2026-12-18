// The arguments of a parallel region on a GPU are passed as pointers in the
// default address space.
//
// The parallel data-sharing wrapper of a `distribute parallel for` reads the
// loop bounds from the shared variable list, in team-shared memory. They are
// loaded through pointers in the default address space: generic
// (addrspace(4)) on SPIR-V, where addrspace(0) is Function (private) storage,
// and addrspace(0) on NVPTX and AMDGPU (AS0).

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=spirv64-amd-amdhsa -emit-llvm-bc %s -o %t-amd-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple spirv64-amd-amdhsa -fopenmp-targets=spirv64-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amd-host.bc -o - | FileCheck %s

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -o - | FileCheck %s --check-prefix=AS0
// RUN: %clang_cc1 -verify -fopenmp -x c -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -debug-info-kind=limited -o - | FileCheck %s --check-prefix=DBG

// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-linux -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm-bc %s -o %t-amdgcn-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c -triple amdgcn-amd-amdhsa -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgcn-host.bc -o - | FileCheck %s --check-prefix=AS0

// expected-no-diagnostics

// CHECK-LABEL: define internal spir_func void @__omp_offloading_{{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined_wrapper(
// CHECK:         call {{.*}}@__kmpc_get_shared_variables(
// CHECK:         load ptr addrspace(4), ptr
// CHECK:         [[LB:%.*]] = load ptr addrspace(4), ptr addrspace(4) %{{.*}}
// CHECK:         [[UB:%.*]] = load ptr addrspace(4), ptr addrspace(4) %{{.*}}
// CHECK:         call spir_func {{.*}}_omp_outlined({{.*}}, ptr addrspace(4) [[LB]], ptr addrspace(4) [[UB]],

// AS0-LABEL: define internal void @__omp_offloading_{{.*}}_loop_bounds_l{{[0-9]+}}_omp_outlined_omp_outlined_wrapper(
// AS0:         call {{.*}}@__kmpc_get_shared_variables(
// AS0:         load ptr, ptr
// AS0:         [[LB:%.*]] = load ptr, ptr %{{.*}}
// AS0:         [[UB:%.*]] = load ptr, ptr %{{.*}}
// AS0:         call void {{.*}}_omp_outlined({{.*}}, ptr [[LB]], ptr [[UB]],
void loop_bounds(int *a) {
#pragma omp target teams map(tofrom : a[:100])
  {
    a[0] = -1;
#pragma omp distribute parallel for
    for (int i = 1; i < 100; ++i)
      a[i] = i;
  }
}

// A pointer into another address space that a parallel region gets by copy
// goes through the shared variable list as a pointer in the default address
// space. The region takes it as that and casts it back, also when debug
// info puts a wrapper around the region (DBG).

// CHECK-LABEL: define {{.*}}void @addrspace_pointer(
// CHECK:         addrspacecast ptr addrspace(3) %{{.*}} to ptr addrspace(4)
// CHECK:         call {{.*}}@__kmpc_parallel_60(

// CHECK-LABEL: define internal spir_func void @addrspace_pointer{{.*}}omp_outlined(
// CHECK-SAME:    , ptr addrspace(4) noundef %{{[^,)]*}})
// CHECK:         [[P_CAST:%.*]] = addrspacecast ptr addrspace(4) %{{.*}} to ptr addrspace(3)
// CHECK:         store ptr addrspace(3) [[P_CAST]], ptr

// CHECK-LABEL: define internal spir_func void @addrspace_pointer{{.*}}omp_outlined_wrapper(
// CHECK:         call {{.*}}@__kmpc_get_shared_variables(
// CHECK:         load ptr addrspace(4), ptr
// CHECK:         [[P:%.*]] = load ptr addrspace(4), ptr addrspace(4) %{{.*}}
// CHECK:         call spir_func {{.*}}omp_outlined({{.*}}, ptr addrspace(4) [[P]])

// AS0-LABEL: define {{.*}}void @addrspace_pointer(
// AS0:         addrspacecast ptr addrspace(3) %{{.*}} to ptr
// AS0:         call {{.*}}@__kmpc_parallel_60(

// AS0-LABEL: define internal void @addrspace_pointer{{.*}}omp_outlined(
// AS0-SAME:    , ptr noundef %{{[^,)]*}})
// AS0:         [[P_CAST:%.*]] = addrspacecast ptr %{{.*}} to ptr addrspace(3)
// AS0:         store ptr addrspace(3) [[P_CAST]], ptr

// AS0-LABEL: define internal void @addrspace_pointer{{.*}}omp_outlined_wrapper(
// AS0:         call {{.*}}@__kmpc_get_shared_variables(
// AS0:         load ptr, ptr
// AS0:         [[P:%.*]] = load ptr, ptr %{{.*}}
// AS0:         call void {{.*}}omp_outlined({{.*}}, ptr [[P]])

// DBG-LABEL: define internal void @addrspace_pointer{{.*}}omp_outlined_debug__(
// DBG-SAME:    , ptr addrspace(3) noundef %{{[^,)]*}})

// DBG-LABEL: define internal void @addrspace_pointer{{.*}}omp_outlined(
// DBG-SAME:    , ptr noundef %{{[^,)]*}})
// DBG:         [[P_CAST:%.*]] = addrspacecast ptr %{{.*}} to ptr addrspace(3)
// DBG:         store ptr addrspace(3) [[P_CAST]], ptr
// DBG:         [[P:%.*]] = load ptr addrspace(3), ptr
// DBG:         call void @addrspace_pointer{{.*}}omp_outlined_debug__({{.*}}, ptr addrspace(3) noundef [[P]])
#pragma omp declare target
void addrspace_pointer(int __attribute__((address_space(3))) *p) {
#pragma omp parallel firstprivate(p)
  p[0] = 1;
}
#pragma omp end declare target
