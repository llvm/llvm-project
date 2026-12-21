// RUN: %clang_cc1 -verify -fopenmp -triple x86_64-unknown-linux-gnu -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -DSEPARATE -triple x86_64-unknown-linux-gnu -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -triple x86_64-unknown-linux-gnu -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-host.bc
// RUN: %clang_cc1 -verify -fopenmp -triple nvptx64-nvidia-cuda -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-host.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -verify -fopenmp -DSEPARATE -triple x86_64-unknown-linux-gnu -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-nvptx-separate-host.bc
// RUN: %clang_cc1 -verify -fopenmp -DSEPARATE -triple nvptx64-nvidia-cuda -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-nvptx-separate-host.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -verify -fopenmp -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgpu-amd-amdhsa -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -DSEPARATE -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgpu-amd-amdhsa -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgpu-amd-amdhsa -emit-llvm-bc %s -o %t-amdgpu-host.bc
// RUN: %clang_cc1 -verify -fopenmp -triple amdgpu-amd-amdhsa -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgpu-host.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -verify -fopenmp -DSEPARATE -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgpu-amd-amdhsa -emit-llvm-bc %s -o %t-amdgpu-separate-host.bc
// RUN: %clang_cc1 -verify -fopenmp -DSEPARATE -triple amdgpu-amd-amdhsa -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-amdgpu-separate-host.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
// expected-no-diagnostics

// Both spellings must produce the same host launch arguments and device bounds.
// Check the thread array in the kernel arguments as well as the scalar argument.
// These unoptimized device bounds reserve 64 additional threads in generic
// mode for the runtime's main warp on both targets.
extern "C" {

// DEVICE-DAG: @__omp_offloading_{{.*}}_constant_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 30, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @constant(
// HOST: store [3 x i32] [i32 2, i32 0, i32 0],
// HOST: store [3 x i32] [i32 30, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 30,
void constant() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
#pragma omp parallel num_threads(30)
  {}
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_clamped_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 8, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @clamped(
// HOST: store [3 x i32] [i32 8, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 8,
void clamped() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(8)
#else
#pragma omp target teams num_teams(2) thread_limit(8)
#endif
#pragma omp parallel num_threads(64)
  {}
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_dynamic_threads_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 40, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @dynamic_threads(
// HOST: [[NT_CMP:%.*]] = icmp ult i32 40, [[NT:%.*]]
// HOST: [[NT_MIN:%.*]] = select i1 [[NT_CMP]], i32 40, i32 [[NT]]
// HOST: [[NT_ARRAY:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[NT_MIN]], 0
// HOST: store [3 x i32] [[NT_ARRAY]],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 [[NT_MIN]],
void dynamic_threads(int n) {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
#pragma omp parallel num_threads(n)
  {}
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_dynamic_limit_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 30, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @dynamic_limit(
// HOST: [[TL_CMP:%.*]] = icmp ult i32 [[TL:%.*]], 30
// HOST: [[TL_MIN:%.*]] = select i1 [[TL_CMP]], i32 [[TL]], i32 30
// HOST: [[TL_ARRAY:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[TL_MIN]], 0
// HOST: store [3 x i32] [[TL_ARRAY]],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 [[TL_MIN]],
void dynamic_limit(int limit) {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(limit)
#else
#pragma omp target teams num_teams(2) thread_limit(limit)
#endif
#pragma omp parallel num_threads(30)
  {}
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_dynamic_both_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 0, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @dynamic_both(
// HOST: [[BOTH_CMP:%.*]] = icmp ult i32 [[BOTH_TL:%.*]], [[BOTH_NT:%.*]]
// HOST: [[BOTH_MIN:%.*]] = select i1 [[BOTH_CMP]], i32 [[BOTH_TL]], i32 [[BOTH_NT]]
// HOST: [[BOTH_ARRAY:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[BOTH_MIN]], 0
// HOST: store [3 x i32] [[BOTH_ARRAY]],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 [[BOTH_MIN]],
void dynamic_both(int limit, int n) {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(limit)
#else
#pragma omp target teams num_teams(2) thread_limit(limit)
#endif
#pragma omp parallel num_threads(n)
  {}
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_serialized_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 30, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @serialized(
// HOST: store [3 x i32] [i32 1, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 1,
void serialized() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
#pragma omp parallel num_threads(30) if(parallel : 0)
  {}
}

// The unmodified if clause on distribute parallel for simd has a captured
// pre-init. Check min(limit, cond ? n : 1) in both host launch arguments.
// DEVICE-DAG: @__omp_offloading_{{.*}}_conditional_limits_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 0, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @conditional_limits(
// HOST: [[COND_THREADS:%.*]] = select i1 {{%.*}}, i32 [[COND_NT:%.*]], i32 1
// HOST: [[COND_CMP:%.*]] = icmp ult i32 [[COND_TL:%.*]], [[COND_THREADS]]
// HOST: [[COND_MIN:%.*]] = select i1 [[COND_CMP]], i32 [[COND_TL]], i32 [[COND_THREADS]]
// HOST: [[COND_ARRAY:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[COND_MIN]], 0
// HOST: store [3 x i32] [[COND_ARRAY]],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 [[COND_MIN]],
void conditional_limits(int cond, int n, int limit) {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(limit)
#else
#pragma omp target teams num_teams(2) thread_limit(limit)
#endif
#pragma omp distribute parallel for simd if(cond) num_threads(n)
  for (int i = 0; i < 100; ++i) {
  }
}

// The shared analysis does not look through the distribute loop body, so both
// spellings retain the teams limit for a separately nested parallel region.
// DEVICE-DAG: @__omp_offloading_{{.*}}_distribute_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 104, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @distribute(
// HOST: store [3 x i32] [i32 40, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 40,
void distribute() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
#pragma omp distribute
  for (int i = 0; i < 100; ++i) {
#pragma omp parallel num_threads(19)
    {}
  }
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_distribute_parallel_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 19, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @distribute_parallel(
// HOST: store [3 x i32] [i32 19, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 19,
void distribute_parallel() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
#pragma omp distribute parallel for num_threads(19)
  for (int i = 0; i < 100; ++i) {
  }
}

// A nested parallel must not replace the outer parallel's launch request.
// DEVICE-DAG: @__omp_offloading_{{.*}}_nested_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 30, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @nested(
// HOST: store [3 x i32] [i32 30, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 30,
void nested() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
#pragma omp parallel num_threads(30)
  {
#pragma omp parallel num_threads(5)
    {}
  }
}

// A direct target/parallel must also retain the outer parallel's thread count.
// DEVICE-DAG: @__omp_offloading_{{.*}}_target_nested_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 30, i32 1, i32 1, i32 0 }
// HOST-LABEL: define {{.*}}void @target_nested(
// HOST: store [3 x i32] [i32 30, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 1, i32 30,
void target_nested() {
#pragma omp target
#pragma omp parallel num_threads(30)
  {
#pragma omp parallel num_threads(5)
    {}
  }
}

// A SIMD loop inside a parallel region must not reduce its thread count.
// DEVICE-DAG: @__omp_offloading_{{.*}}_target_parallel_simd_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 30, i32 1, i32 1, i32 0 }
// HOST-LABEL: define {{.*}}void @target_parallel_simd(
// HOST: store [3 x i32] [i32 30, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 1, i32 30,
void target_parallel_simd() {
#pragma omp target
#pragma omp parallel num_threads(30)
  {
#pragma omp for simd
    for (int i = 0; i < 100; ++i) {
    }
  }
}

// Multiple parallel regions must retain the teams limit.
// DEVICE-DAG: @__omp_offloading_{{.*}}_multiple_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 104, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @multiple(
// HOST: store [3 x i32] [i32 40, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 40,
void multiple() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
  {
#pragma omp parallel num_threads(30)
    {}
#pragma omp parallel num_threads(40)
    {}
  }
}

// Retain the teams limit even when both parallel regions request fewer threads.
// DEVICE-DAG: @__omp_offloading_{{.*}}_multiple_below_limit_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 104, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @multiple_below_limit(
// HOST: store [3 x i32] [i32 40, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 40,
void multiple_below_limit() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
  {
#pragma omp parallel num_threads(30)
    {}
#pragma omp parallel num_threads(35)
    {}
  }
}

// DEVICE-DAG: @__omp_offloading_{{.*}}_no_parallel_l{{[0-9]+}}_kernel_environment = {{.*}}i32 1, i32 104, i32 2, i32 2, i32 0 }
// HOST-LABEL: define {{.*}}void @no_parallel(
// HOST: store [3 x i32] [i32 40, i32 0, i32 0],
// HOST: call i32 @__tgt_target_kernel({{.*}}i32 2, i32 40,
void no_parallel() {
#ifdef SEPARATE
#pragma omp target
#pragma omp teams num_teams(2) thread_limit(40)
#else
#pragma omp target teams num_teams(2) thread_limit(40)
#endif
  {}
}

} // extern "C"
