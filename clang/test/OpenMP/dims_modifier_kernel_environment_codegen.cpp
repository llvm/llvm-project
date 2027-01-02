// Test that the kernel environment and the kernel attributes keep the
// constant team and thread bounds of unidimensional launches, and that no
// bounds are derived from multidimensional num_teams and thread_limit clauses.

// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple nvptx64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -o %t-nvptx.ll
// RUN: FileCheck %s --input-file=%t-nvptx.ll --check-prefixes=ONE,NVPTX-ONE
// RUN: FileCheck %s --input-file=%t-nvptx.ll --check-prefixes=MULTI,NVPTX-MULTI
// RUN: FileCheck %s --input-file=%t-nvptx.ll --check-prefixes=EXTRA,NVPTX-EXTRA
// RUN: FileCheck %s --input-file=%t-nvptx.ll --check-prefixes=SIMD,NVPTX-SIMD
// RUN: FileCheck %s --input-file=%t-nvptx.ll --check-prefixes=NESTED-SIMD,NVPTX-NESTED-SIMD
// RUN: FileCheck %s --input-file=%t-nvptx.ll --check-prefixes=TEAMS-SIMD,NVPTX-TEAMS-SIMD

// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm-bc %s -o %t-amdgpu-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple amdgcn-amd-amdhsa -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgpu-host.bc -o %t-amdgpu.ll
// RUN: FileCheck %s --input-file=%t-amdgpu.ll --check-prefixes=ONE,AMDGPU-ONE
// RUN: FileCheck %s --input-file=%t-amdgpu.ll --check-prefixes=MULTI,AMDGPU-MULTI
// RUN: FileCheck %s --input-file=%t-amdgpu.ll --check-prefixes=EXTRA,AMDGPU-EXTRA
// RUN: FileCheck %s --input-file=%t-amdgpu.ll --check-prefixes=SIMD,AMDGPU-SIMD
// RUN: FileCheck %s --input-file=%t-amdgpu.ll --check-prefixes=NESTED-SIMD,AMDGPU-NESTED-SIMD
// RUN: FileCheck %s --input-file=%t-amdgpu.ll --check-prefixes=TEAMS-SIMD,AMDGPU-TEAMS-SIMD
// expected-no-diagnostics

// A single dimension keeps the constant bounds.
void gpu_one_dimension() {
#pragma omp target teams distribute parallel for num_teams(dims(1): 5) thread_limit(dims(1): 16)
  for (int i = 0; i < 4; ++i) {}
}

// Multidimensional bounds are unknown to the kernel.
void gpu_multiple_dimensions() {
#pragma omp target teams distribute parallel for num_teams(dims(2): 3, 2) thread_limit(dims(2): 32, 8)
  for (int i = 0; i < 4; ++i) {}
}

// A unidimensional num_threads bounds a multidimensional thread_limit.
void gpu_extra_limit_dimensions() {
#pragma omp target teams distribute parallel for thread_limit(dims(3): 64, 8, 4) num_threads(24)
  for (int i = 0; i < 4; ++i) {}
}

// A simd region runs on one thread, so a multidimensional thread_limit still
// gives a unidimensional bound of one thread.
void gpu_combined_simd() {
#pragma omp target teams distribute simd thread_limit(dims(2): 32, 8)
  for (int i = 0; i < 4; ++i) {}
}

void gpu_nested_simd() {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp distribute simd
  for (int i = 0; i < 4; ++i) {}
}

void gpu_nested_teams_simd() {
#pragma omp target
#pragma omp teams thread_limit(dims(2): 32, 8)
#pragma omp distribute simd
  for (int i = 0; i < 4; ++i) {}
}

// Each kernel is checked by its own prefixes, so the checks do not depend on
// the order of the kernels or their attribute groups. The kernel environment
// and the start of the attribute group are common to both targets, and the
// bound attributes are target-specific.
//
// In the kernel environment, the configuration fields after the execution mode
// are: MinThreads, MaxThreads, MinTeams, MaxTeams, and ReductionDataSize. All
// kernels but gpu_nested_simd and gpu_nested_teams_simd run in an SPMD mode,
// so MaxThreads is not extended for a generic-mode main warp. These two run in
// generic mode, so their bound of one thread is extended by a 64-thread warp.
// The string attributes of a group are printed sorted by name.

// ONE: @{{.*}}gpu_one_dimension{{.*}}_kernel_environment = weak_odr protected {{.*}}constant %struct.KernelEnvironmentTy { %struct.ConfigurationEnvironmentTy { i8 {{[0-9]+}}, i8 {{[0-9]+}}, i8 {{[0-9]+}}, i32 1, i32 16, i32 5, i32 5, i32 0 },
// ONE: define {{.*}}@{{.*}}gpu_one_dimensionv_l{{[0-9]+}}({{.*}}) #[[ATTR:[0-9]+]] {
// ONE: attributes #[[ATTR]] = {
// NVPTX-ONE-SAME: "nvvm.maxclusterrank"="5"
// NVPTX-ONE-SAME: "nvvm.maxntid"="16"
// AMDGPU-ONE-SAME: "amdgpu-flat-work-group-size"="1,16"
// AMDGPU-ONE-SAME: "amdgpu-max-num-workgroups"="5,1,1"
// ONE-SAME: "omp_target_num_teams"="5"
// ONE-SAME: "omp_target_thread_limit"="16"

// MULTI: @{{.*}}gpu_multiple_dimensions{{.*}}_kernel_environment = weak_odr protected {{.*}}constant %struct.KernelEnvironmentTy { %struct.ConfigurationEnvironmentTy { i8 {{[0-9]+}}, i8 {{[0-9]+}}, i8 {{[0-9]+}}, i32 1, i32 0, i32 1, i32 0, i32 0 },
// MULTI: define {{.*}}@{{.*}}gpu_multiple_dimensionsv_l{{[0-9]+}}({{.*}}) #[[ATTR:[0-9]+]] {
// MULTI: attributes #[[ATTR]] = {
// NVPTX-MULTI-NOT: "nvvm.maxclusterrank"
// NVPTX-MULTI-NOT: "nvvm.maxntid"
// AMDGPU-MULTI-NOT: "amdgpu-flat-work-group-size"
// AMDGPU-MULTI-NOT: "amdgpu-max-num-workgroups"
// MULTI-NOT: "omp_target_num_teams"
// MULTI-NOT: "omp_target_thread_limit"
// MULTI-SAME: }{{$}}

// EXTRA: @{{.*}}gpu_extra_limit_dimensions{{.*}}_kernel_environment = weak_odr protected {{.*}}constant %struct.KernelEnvironmentTy { %struct.ConfigurationEnvironmentTy { i8 {{[0-9]+}}, i8 {{[0-9]+}}, i8 {{[0-9]+}}, i32 1, i32 24, i32 0, i32 0, i32 0 },
// EXTRA: define {{.*}}@{{.*}}gpu_extra_limit_dimensionsv_l{{[0-9]+}}({{.*}}) #[[ATTR:[0-9]+]] {
// EXTRA: attributes #[[ATTR]] = {
// NVPTX-EXTRA-NOT: "nvvm.maxclusterrank"
// NVPTX-EXTRA-SAME: "nvvm.maxntid"="24"
// AMDGPU-EXTRA-SAME: "amdgpu-flat-work-group-size"="1,24"
// AMDGPU-EXTRA-NOT: "amdgpu-max-num-workgroups"
// EXTRA-NOT: "omp_target_num_teams"
// EXTRA-SAME: "omp_target_thread_limit"="24"
// EXTRA-SAME: }{{$}}

// SIMD: @{{.*}}gpu_combined_simd{{.*}}_kernel_environment = weak_odr protected {{.*}}constant %struct.KernelEnvironmentTy { %struct.ConfigurationEnvironmentTy { i8 {{[0-9]+}}, i8 {{[0-9]+}}, i8 {{[0-9]+}}, i32 1, i32 1, i32 0, i32 0, i32 0 },
// SIMD: define {{.*}}@{{.*}}gpu_combined_simdv_l{{[0-9]+}}({{.*}}) #[[ATTR:[0-9]+]] {
// SIMD: attributes #[[ATTR]] = {
// NVPTX-SIMD-NOT: "nvvm.maxclusterrank"
// NVPTX-SIMD-SAME: "nvvm.maxntid"="1"
// AMDGPU-SIMD-SAME: "amdgpu-flat-work-group-size"="1,1"
// AMDGPU-SIMD-NOT: "amdgpu-max-num-workgroups"
// SIMD-NOT: "omp_target_num_teams"
// SIMD-SAME: "omp_target_thread_limit"="1"
// SIMD-SAME: }{{$}}

// NESTED-SIMD: @{{.*}}gpu_nested_simd{{.*}}_kernel_environment = weak_odr protected {{.*}}constant %struct.KernelEnvironmentTy { %struct.ConfigurationEnvironmentTy { i8 {{[0-9]+}}, i8 {{[0-9]+}}, i8 {{[0-9]+}}, i32 1, i32 65, i32 0, i32 0, i32 0 },
// NESTED-SIMD: define {{.*}}@{{.*}}gpu_nested_simdv_l{{[0-9]+}}({{.*}}) #[[ATTR:[0-9]+]] {
// NESTED-SIMD: attributes #[[ATTR]] = {
// NVPTX-NESTED-SIMD-NOT: "nvvm.maxclusterrank"
// NVPTX-NESTED-SIMD-SAME: "nvvm.maxntid"="65"
// AMDGPU-NESTED-SIMD-SAME: "amdgpu-flat-work-group-size"="1,65"
// AMDGPU-NESTED-SIMD-NOT: "amdgpu-max-num-workgroups"
// NESTED-SIMD-NOT: "omp_target_num_teams"
// NESTED-SIMD-SAME: "omp_target_thread_limit"="65"
// NESTED-SIMD-SAME: }{{$}}

// TEAMS-SIMD: @{{.*}}gpu_nested_teams_simd{{.*}}_kernel_environment = weak_odr protected {{.*}}constant %struct.KernelEnvironmentTy { %struct.ConfigurationEnvironmentTy { i8 {{[0-9]+}}, i8 {{[0-9]+}}, i8 {{[0-9]+}}, i32 1, i32 65, i32 0, i32 0, i32 0 },
// TEAMS-SIMD: define {{.*}}@{{.*}}gpu_nested_teams_simdv_l{{[0-9]+}}({{.*}}) #[[ATTR:[0-9]+]] {
// TEAMS-SIMD: attributes #[[ATTR]] = {
// NVPTX-TEAMS-SIMD-NOT: "nvvm.maxclusterrank"
// NVPTX-TEAMS-SIMD-SAME: "nvvm.maxntid"="65"
// AMDGPU-TEAMS-SIMD-SAME: "amdgpu-flat-work-group-size"="1,65"
// AMDGPU-TEAMS-SIMD-NOT: "amdgpu-max-num-workgroups"
// TEAMS-SIMD-NOT: "omp_target_num_teams"
// TEAMS-SIMD-SAME: "omp_target_thread_limit"="65"
// TEAMS-SIMD-SAME: }{{$}}
