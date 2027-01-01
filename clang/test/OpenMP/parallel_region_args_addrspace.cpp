// A function that a parallel region shares by reference is a pointer into
// the address space for code, which is not the default one on spirv64-intel.
// It goes through the shared variable list as a pointer in the default
// address space. The region takes it as that and casts it back (REF), also
// when debug info puts a wrapper around the region (REF-DBG).

// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -o - | FileCheck %s --check-prefix=REF
// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -debug-info-kind=limited -o - | FileCheck %s --check-prefix=REF-DBG

// expected-no-diagnostics

// REF-LABEL: define {{.*}}void @_Z18function_referenceRFvvE(
// REF:         addrspacecast ptr addrspace(9) %{{.*}} to ptr addrspace(4)
// REF:         call {{.*}}@__kmpc_parallel_60(

// REF-LABEL: define internal {{.*}}void @_Z18function_referenceRFvvE_omp_outlined(
// REF-SAME:    , ptr addrspace(4) noundef %{{[^,)]*}})
// REF:         [[FN_CAST:%.*]] = addrspacecast ptr addrspace(4) %{{.*}} to ptr addrspace(9)
// REF:         store ptr addrspace(9) [[FN_CAST]], ptr

// REF-DBG-LABEL: define internal {{.*}}void @_Z18function_referenceRFvvE_omp_outlined_debug__(
// REF-DBG-SAME:    , ptr addrspace(9) {{[^,%]*}}%{{[^,)]*}})

// REF-DBG-LABEL: define internal {{.*}}void @_Z18function_referenceRFvvE_omp_outlined(
// REF-DBG-SAME:    , ptr addrspace(4) noundef %{{[^,)]*}})
// REF-DBG:         [[FN_CAST:%.*]] = addrspacecast ptr addrspace(4) %{{.*}} to ptr addrspace(9)
// REF-DBG:         store ptr addrspace(9) [[FN_CAST]], ptr{{[^%]*}}[[FN_TMP:%[^,]+]],
// REF-DBG:         load ptr addrspace(4), ptr
// REF-DBG:         [[FN:%.*]] = load ptr addrspace(9), ptr{{[^%]*}}[[FN_TMP]],
// REF-DBG:         call {{.*}}@_Z18function_referenceRFvvE_omp_outlined_debug__({{.*}}, ptr addrspace(9) noundef [[FN]])
#pragma omp declare target
void function_reference(void (&fn)(void)) {
#pragma omp parallel
  fn();
}
#pragma omp end declare target
