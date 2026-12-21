// RUN: %clang_cc1 -fopenmp -x c++ -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgpu-amd-amdhsa -emit-llvm-bc %s -o %t-amdgpu-host.bc
// RUN: %clang_cc1 -fopenmp -x c++ -triple amdgpu-amd-amdhsa -fopenmp-targets=amdgpu-amd-amdhsa -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgpu-host.bc -o - | FileCheck -check-prefixes=CHECK,CHECK-AMDGPU %s
// RUN: %clang_cc1 -fopenmp -x c++ -triple x86_64-unknown-linux-gnu -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -fopenmp -x c++ -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -o - | FileCheck -check-prefixes=CHECK,CHECK-NVPTX %s
// RUN: %clang_cc1 -fopenmp -x c++ -triple x86_64-unknown-linux-gnu -fopenmp-targets=spirv64-intel -emit-llvm-bc %s -o %t-spirv-host.bc
// RUN: %clang_cc1 -fopenmp -x c++ -triple spirv64-intel -fopenmp-targets=spirv64-intel -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-spirv-host.bc -o - | FileCheck -check-prefix=CHECK %s

void case1(int n) {
#pragma omp target teams distribute parallel for simd num_teams(2)
  for (int i = 0; i < n; ++i)
    ;
}

void case2(int n) {
#pragma omp target teams distribute parallel for simd ompx_attribute(__attribute__((launch_bounds(32, 3))))
  for (int i = 0; i < n; ++i)
    ;
}

void case3(int n) {
#pragma omp target teams distribute parallel for simd ompx_attribute(__attribute__((launch_bounds(64, 4, 5))))
  for (int i = 0; i < n; ++i)
    ;
}

// CHECK: define weak_odr protected {{amdgpu|ptx|spir}}_kernel void @{{.*__Z5case1i.*}} #[[CASE1:[0-9]+]] {
// CHECK: define weak_odr protected {{amdgpu|ptx|spir}}_kernel void @{{.*__Z5case2i.*}} #[[CASE2:[0-9]+]] {
// CHECK: define weak_odr protected {{amdgpu|ptx|spir}}_kernel void @{{.*__Z5case3i.*}} #[[CASE3:[0-9]+]] {

// CHECK: attributes #[[CASE1]] = {
// CHECK-AMDGPU-SAME: "amdgpu-max-num-workgroups"="2,1,1"
// CHECK-NVPTX-SAME: "nvvm.maxclusterrank"="2"
// CHECK-SAME: "omp_target_num_teams"="2"
// CHECK-SAME: }

// CHECK: attributes #[[CASE2]] = {
// CHECK-NOT: "amdgpu-max-num-workgroups"
// CHECK-NOT: "nvvm.maxclusterrank"
// CHECK-NOT: "omp_target_num_teams"
// CHECK-SAME: }

// CHECK: attributes #[[CASE3]] = {
// CHECK-NOT: "omp_target_num_teams"
// CHECK-AMDGPU-SAME: "amdgpu-max-num-workgroups"="5,1,1"
// CHECK-NVPTX-SAME: "nvvm.maxclusterrank"="5"
// CHECK-NOT: "omp_target_num_teams"
// CHECK-SAME: }
