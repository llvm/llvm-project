// Check only launch configuration and representative CPU target lowering.
// Test host codegen.
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=CHECK1
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -std=c++11 -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-pch -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -std=c++11 -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --check-prefix=CHECK1
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=CHECK3
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -std=c++11 -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-pch -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -std=c++11 -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --check-prefix=CHECK3

// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-llvm %s -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -std=c++11 -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-pch -o %t %s
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -std=c++11 -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-llvm %s -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -std=c++11 -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-pch -o %t %s
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -std=c++11 -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"

// Test target codegen - host bc file has to be created first.
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-llvm-bc %s -o %t-ppc-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-ppc-host.bc -o - | FileCheck %s --check-prefix=CHECK9
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -std=c++11 -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-pch -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-ppc-host.bc -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -std=c++11 -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-ppc-host.bc -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --check-prefix=CHECK9
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-llvm-bc %s -o %t-x86-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-x86-host.bc -o - | FileCheck %s --check-prefix=CHECK11
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -std=c++11 -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-pch -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-x86-host.bc -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -std=c++11 -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-x86-host.bc -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --check-prefix=CHECK11

// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-llvm-bc %s -o %t-ppc-host.bc
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-ppc-host.bc -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -std=c++11 -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -emit-pch -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-ppc-host.bc -o %t %s
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -triple powerpc64le-unknown-unknown -fopenmp-targets=powerpc64le-ibm-linux-gnu -std=c++11 -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-ppc-host.bc -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-llvm-bc %s -o %t-x86-host.bc
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-x86-host.bc -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -std=c++11 -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -emit-pch -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-x86-host.bc -o %t %s
// RUN: %clang_cc1 -fopenmp-simd -fopenmp-version=61 -x c++ -triple i386-unknown-unknown -fopenmp-targets=i386-pc-linux-gnu -std=c++11 -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-x86-host.bc -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s --implicit-check-not="{{__kmpc|__tgt}}"

// expected-no-diagnostics

#ifndef HEADER
#define HEADER

// Exercise the dimension counts passed to target kernel launches. The first
// count is also passed directly to __tgt_target_kernel; the remaining counts
// are available through the three-element arrays in the kernel arguments.

// A single dimension with dims must retain the ordinary scalar behavior.
void one_dimensional_modifiers() {
#pragma omp target teams num_teams(dims(1): 3) thread_limit(dims(1): 16)
  {}
}

void target_without_clauses() {
#pragma omp target
  {}
}

// Target teams can specify independent numbers of teams and threads.
void target_teams_num_teams_only() {
#pragma omp target teams num_teams(dims(3): 2, 3, 4)
  {}
}

void target_teams_num_teams_dynamic(int teams_x, int teams_y) {
#pragma omp target teams num_teams(dims(2): teams_x, teams_y)
  {}
}

void target_teams_thread_limit_only() {
#pragma omp target teams thread_limit(dims(3): 32, 8, 4)
  {}
}

void target_teams_limits() {
#pragma omp target teams num_teams(dims(2): 3, 2) thread_limit(dims(2): 16, 8)
  {}
}

void target_thread_limit_only() {
#pragma omp target thread_limit(dims(2): 32, 8)
  {}
}

void target_nested_parallel(int threads_x, int threads_y) {
#pragma omp target thread_limit(dims(2): 32, 8)
#pragma omp parallel num_threads(dims(2): threads_x, threads_y)
  {}
}

void target_nested_teams_parallel() {
#pragma omp target
#pragma omp teams thread_limit(dims(2): 32, 8)
#pragma omp parallel num_threads(dims(2): 16, 4)
  {}
}

void nested_teams_limit_overrides_target_limit() {
#pragma omp target thread_limit(dims(2): 64, 16)
#pragma omp teams thread_limit(dims(2): 32, 8)
  {}
}

void target_teams_distribute() {
#pragma omp target teams distribute thread_limit(dims(2): 32, 8)
  for (int i = 0; i < 4; ++i) {}
}

void target_teams_distribute_parallel_for() {
#pragma omp target teams distribute parallel for thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  for (int i = 0; i < 4; ++i) {}
}

void target_teams_distribute_parallel_for_simd() {
#pragma omp target teams distribute parallel for simd thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  for (int i = 0; i < 4; ++i) {}
}

void target_teams_distribute_simd() {
#pragma omp target teams distribute simd num_teams(dims(2): 3, 2) thread_limit(dims(2): 32, 8)
  for (int i = 0; i < 4; ++i) {}
}

void target_teams_loop() {
#pragma omp target teams loop num_teams(dims(2): 3, 2) thread_limit(dims(2): 32, 8)
  for (int i = 0; i < 4; ++i) {}
}

// Combined parallel directives pass num_threads values to the launch.
void target_parallel_thread_limit_only() {
#pragma omp target parallel thread_limit(dims(2): 32, 8)
  {}
}

void target_parallel_one_thread_dimension() {
#pragma omp target parallel num_threads(dims(1): 16)
  {}
}

void target_parallel_for() {
#pragma omp target parallel for thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  for (int i = 0; i < 4; ++i) {}
}

void target_parallel_for_simd() {
#pragma omp target parallel for simd thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  for (int i = 0; i < 4; ++i) {}
}

void target_parallel_loop() {
#pragma omp target parallel loop thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  for (int i = 0; i < 4; ++i) {}
}

// Both clauses constrain each dimension separately.
void target_parallel_dynamic(int limit_x, int limit_y, int threads_x,
                             int threads_y) {
#pragma omp target parallel thread_limit(dims(2): limit_x, limit_y) num_threads(dims(2): threads_x, threads_y)
  {}
}

void target_parallel_constant_limit(int threads_x, int threads_y) {
#pragma omp target parallel thread_limit(dims(2): 32, 8) num_threads(dims(2): threads_x, threads_y)
  {}
}

void target_parallel_dynamic_limit(int limit_x, int limit_y) {
#pragma omp target parallel thread_limit(dims(2): limit_x, limit_y) num_threads(dims(2): 16, 4)
  {}
}

void target_parallel_minimum() {
#pragma omp target parallel thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 16)
  {}
}

void target_parallel_three_dimensions() {
#pragma omp target parallel thread_limit(dims(3): 32, 8, 4) num_threads(dims(3): 16, 16, 2)
  {}
}

void target_parallel_all_ones() {
#pragma omp target parallel thread_limit(dims(2): 32, 8) num_threads(dims(2): 1, 1)
  {}
}

void nested_target_teams_parallel() {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp parallel num_threads(dims(2): 16, 4)
  {}
}

void nested_target_teams_distribute_parallel_for() {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp distribute parallel for num_threads(dims(2): 16, 4)
  for (int i = 0; i < 4; ++i) {}
}

void conditional_target_parallel_with_limit(int cond) {
#pragma omp target parallel if(parallel: cond) thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  {}
}

// A constant false condition selects one thread.
void disabled_target_parallel() {
#pragma omp target parallel if(parallel: 0) thread_limit(dims(2): 32, 8) num_threads(dims(2): 16, 4)
  {}
}

// A longer thread_limit leaves the extra launch dimensions at one thread.

void extra_limit_dimensions_1() {
#pragma omp target parallel thread_limit(dims(2): 32, 8) num_threads(16)
  {}
}

void extra_limit_dimensions_2() {
#pragma omp target parallel thread_limit(dims(2): 32, 8) num_threads(dims(1): 16)
  {}
}

void extra_limit_dimensions_3() {
#pragma omp target parallel thread_limit(dims(3): 32, 8, 4) num_threads(16)
  {}
}

void extra_limit_dimensions_4() {
#pragma omp target parallel thread_limit(dims(3): 32, 8, 4) num_threads(dims(1): 16)
  {}
}

void extra_limit_dimensions_5() {
#pragma omp target parallel thread_limit(dims(3): 32, 8, 4) num_threads(dims(2): 16, 4)
  {}
}

// Without num_threads, the thread_limit values are used for all dimensions.
void nested_parallel_without_num_threads() {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp parallel
  {}
}

void conditional_target_parallel_limit_only(int cond) {
#pragma omp target parallel if(parallel: cond) thread_limit(dims(2): 32, 8)
  {}
}

// A teams directive nested in target provides the number of teams.
void target_nested_teams_num_teams(int teams_x, int teams_y) {
#pragma omp target
#pragma omp teams num_teams(dims(2): teams_x, teams_y)
  {}
}

void target_nested_teams_constant_num_teams() {
#pragma omp target
#pragma omp teams num_teams(dims(2): 3, 2)
  {}
}

// Mixed constant and dynamic numbers of teams.
void target_teams_mixed_num_teams(int teams_y) {
#pragma omp target teams num_teams(dims(2): 3, teams_y)
  {}
}

void target_nested_teams_mixed_num_teams(int teams_y) {
#pragma omp target
#pragma omp teams num_teams(dims(2): 3, teams_y)
  {}
}

// Mixed constant and dynamic values must not collapse to one thread.
void target_parallel_mixed_limit(int limit_y) {
#pragma omp target parallel thread_limit(dims(2): 1, limit_y)
  {}
}

void target_parallel_mixed_num_threads(int threads_y) {
#pragma omp target parallel thread_limit(dims(2): 32, 8) num_threads(dims(2): 1, threads_y)
  {}
}

void target_nested_parallel_mixed_limit(int limit_y) {
#pragma omp target thread_limit(dims(2): 1, limit_y)
#pragma omp parallel
  {}
}

void target_nested_teams_mixed_limit(int limit_y) {
#pragma omp target
#pragma omp teams thread_limit(dims(2): 1, limit_y)
  {}
}

void target_teams_nested_parallel_mixed_num_threads(int threads_y) {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp parallel num_threads(dims(2): 1, threads_y)
  {}
}

void target_nested_teams_parallel_mixed_num_threads(int threads_y) {
#pragma omp target
#pragma omp teams thread_limit(dims(2): 32, 8)
#pragma omp parallel num_threads(dims(2): 1, threads_y)
  {}
}

// A nested parallel with a false condition uses one thread per dimension.
void target_teams_nested_disabled_parallel() {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp parallel if(0)
  {}
}

void target_nested_disabled_parallel() {
#pragma omp target thread_limit(dims(2): 32, 8)
#pragma omp parallel if(0)
  {}
}

// A simd region runs on one thread. The combined forms return a single
// dimension, while the nested forms pad the thread_limit dimensions with one
// thread. Both launch one thread.
void target_simd_limit() {
#pragma omp target simd thread_limit(dims(2): 32, 8)
  for (int i = 0; i < 4; ++i) {}
}

void target_nested_simd_limit() {
#pragma omp target thread_limit(dims(2): 32, 8)
#pragma omp simd
  for (int i = 0; i < 4; ++i) {}
}

void target_teams_nested_simd_limit() {
#pragma omp target teams thread_limit(dims(2): 32, 8)
#pragma omp distribute simd
  for (int i = 0; i < 4; ++i) {}
}

void target_nested_teams_simd_limit() {
#pragma omp target
#pragma omp teams thread_limit(dims(2): 32, 8)
#pragma omp distribute simd
  for (int i = 0; i < 4; ++i) {}
}

#endif

// Verify the launch dimensions for each directive.

// CHECK1-LABEL: define {{[^@]+}}@_Z25one_dimensional_modifiersv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 3, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z22target_without_clausesv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 -1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 -1, i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z27target_teams_num_teams_onlyv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 2, i32 3, i32 4], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 2, i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z30target_teams_num_teams_dynamicii
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[FIRST_TEAMS:%.*]], 0
// CHECK1: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [[TEAMS_DIM0]], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 [[FIRST_TEAMS]], i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z30target_teams_thread_limit_onlyv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 4], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z19target_teams_limitsv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24target_thread_limit_onlyv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 -1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 -1, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z22target_nested_parallelii
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP0:%.*]] = icmp ult i32 32, [[THREADS_RIGHT0:%.*]]
// CHECK1: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 32, i32 [[THREADS_RIGHT0]]
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK1: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z28target_nested_teams_parallelv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z41nested_teams_limit_overrides_target_limitv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z23target_teams_distributev
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z36target_teams_distribute_parallel_forv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z41target_teams_distribute_parallel_for_simdv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z28target_teams_distribute_simdv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z17target_teams_loopv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z33target_parallel_thread_limit_onlyv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z36target_parallel_one_thread_dimensionv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z19target_parallel_forv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24target_parallel_for_simdv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z20target_parallel_loopv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z23target_parallel_dynamiciiii
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP0:%.*]] = icmp ult i32 [[THREADS_LEFT0:%.*]], [[THREADS_RIGHT0:%.*]]
// CHECK1: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 [[THREADS_LEFT0]], i32 [[THREADS_RIGHT0]]
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 [[THREADS_LEFT1:%.*]], [[THREADS_RIGHT1:%.*]]
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 [[THREADS_LEFT1]], i32 [[THREADS_RIGHT1]]
// CHECK1: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z30target_parallel_constant_limitii
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP0:%.*]] = icmp ult i32 32, [[THREADS_RIGHT0:%.*]]
// CHECK1: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 32, i32 [[THREADS_RIGHT0]]
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK1: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z29target_parallel_dynamic_limitii
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP0:%.*]] = icmp ult i32 [[THREADS_LEFT0:%.*]], 16
// CHECK1: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 [[THREADS_LEFT0]], i32 16
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 [[THREADS_LEFT1:%.*]], 4
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 [[THREADS_LEFT1]], i32 4
// CHECK1: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z23target_parallel_minimumv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z32target_parallel_three_dimensionsv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 8, i32 2], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24target_parallel_all_onesv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z28nested_target_teams_parallelv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z43nested_target_teams_distribute_parallel_forv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z38conditional_target_parallel_with_limiti
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_SEL0:%.*]] = select i1 {{%.*}}, i32 16, i32 1
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 {{%.*}}, i32 4, i32 1
// CHECK1: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24disabled_target_parallelv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_1v
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_2v
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_3v
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 1, i32 1], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_4v
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 1, i32 1], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_5v
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 16, i32 4, i32 1], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z35nested_parallel_without_num_threadsv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z38conditional_target_parallel_limit_onlyi
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_SEL0:%.*]] = select i1 {{%.*}}, i32 32, i32 1
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 {{%.*}}, i32 8, i32 1
// CHECK1: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z29target_nested_teams_num_teamsii
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[FIRST_TEAMS:%.*]], 0
// CHECK1: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [[TEAMS_DIM0]], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 [[FIRST_TEAMS]], i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z38target_nested_teams_constant_num_teamsv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z28target_teams_mixed_num_teamsi
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [i32 3, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z35target_nested_teams_mixed_num_teamsi
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [i32 3, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 0, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z27target_parallel_mixed_limiti
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z33target_parallel_mixed_num_threadsi
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z34target_nested_parallel_mixed_limiti
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z31target_nested_teams_mixed_limiti
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z46target_teams_nested_parallel_mixed_num_threadsi
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z46target_nested_teams_parallel_mixed_num_threadsi
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK1: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK1: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 [[THREADS_SEL1]], 1
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z37target_teams_nested_disabled_parallelv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z31target_nested_disabled_parallelv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z17target_simd_limitv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z24target_nested_simd_limitv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z30target_teams_nested_simd_limitv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK1-LABEL: define {{[^@]+}}@_Z30target_nested_teams_simd_limitv
// CHECK1: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK1: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 72
// CHECK1: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK1: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i64 84
// CHECK1: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK1: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// Verify the launch dimensions for each directive.

// CHECK3-LABEL: define {{[^@]+}}@_Z25one_dimensional_modifiersv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 3, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z22target_without_clausesv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 -1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 -1, i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z27target_teams_num_teams_onlyv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 2, i32 3, i32 4], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 2, i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z30target_teams_num_teams_dynamicii
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[FIRST_TEAMS:%.*]], 0
// CHECK3: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [[TEAMS_DIM0]], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 [[FIRST_TEAMS]], i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z30target_teams_thread_limit_onlyv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 4], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z19target_teams_limitsv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24target_thread_limit_onlyv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 -1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 -1, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z22target_nested_parallelii
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP0:%.*]] = icmp ult i32 32, [[THREADS_RIGHT0:%.*]]
// CHECK3: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 32, i32 [[THREADS_RIGHT0]]
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK3: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z28target_nested_teams_parallelv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z41nested_teams_limit_overrides_target_limitv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z23target_teams_distributev
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z36target_teams_distribute_parallel_forv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z41target_teams_distribute_parallel_for_simdv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z28target_teams_distribute_simdv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z17target_teams_loopv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z33target_parallel_thread_limit_onlyv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z36target_parallel_one_thread_dimensionv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z19target_parallel_forv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24target_parallel_for_simdv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z20target_parallel_loopv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z23target_parallel_dynamiciiii
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP0:%.*]] = icmp ult i32 [[THREADS_LEFT0:%.*]], [[THREADS_RIGHT0:%.*]]
// CHECK3: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 [[THREADS_LEFT0]], i32 [[THREADS_RIGHT0]]
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 [[THREADS_LEFT1:%.*]], [[THREADS_RIGHT1:%.*]]
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 [[THREADS_LEFT1]], i32 [[THREADS_RIGHT1]]
// CHECK3: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z30target_parallel_constant_limitii
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP0:%.*]] = icmp ult i32 32, [[THREADS_RIGHT0:%.*]]
// CHECK3: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 32, i32 [[THREADS_RIGHT0]]
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK3: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z29target_parallel_dynamic_limitii
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP0:%.*]] = icmp ult i32 [[THREADS_LEFT0:%.*]], 16
// CHECK3: [[THREADS_SEL0:%.*]] = select i1 [[THREADS_CMP0]], i32 [[THREADS_LEFT0]], i32 16
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 [[THREADS_LEFT1:%.*]], 4
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 [[THREADS_LEFT1]], i32 4
// CHECK3: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z23target_parallel_minimumv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z32target_parallel_three_dimensionsv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 8, i32 2], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24target_parallel_all_onesv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z28nested_target_teams_parallelv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z43nested_target_teams_distribute_parallel_forv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z38conditional_target_parallel_with_limiti
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_SEL0:%.*]] = select i1 {{%.*}}, i32 16, i32 1
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 {{%.*}}, i32 4, i32 1
// CHECK3: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24disabled_target_parallelv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_1v
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_2v
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_3v
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 1, i32 1], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_4v
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 1, i32 1], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24extra_limit_dimensions_5v
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 16, i32 4, i32 1], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 16, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z35nested_parallel_without_num_threadsv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 32, i32 8, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 32, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z38conditional_target_parallel_limit_onlyi
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_SEL0:%.*]] = select i1 {{%.*}}, i32 32, i32 1
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 {{%.*}}, i32 8, i32 1
// CHECK3: [[THREADS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[THREADS_SEL0]], 0
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [[THREADS_DIM0]], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 [[THREADS_SEL0]], {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z29target_nested_teams_num_teamsii
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_DIM0:%.*]] = insertvalue [3 x i32] zeroinitializer, i32 [[FIRST_TEAMS:%.*]], 0
// CHECK3: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [[TEAMS_DIM0]], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 [[FIRST_TEAMS]], i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z38target_nested_teams_constant_num_teamsv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 3, i32 2, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z28target_teams_mixed_num_teamsi
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [i32 3, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z35target_nested_teams_mixed_num_teamsi
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_DIM1:%.*]] = insertvalue [3 x i32] [i32 3, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [[TEAMS_DIM1]], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] zeroinitializer, ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 3, i32 0, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z27target_parallel_mixed_limiti
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z33target_parallel_mixed_num_threadsi
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z34target_nested_parallel_mixed_limiti
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z31target_nested_teams_mixed_limiti
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 {{%.*}}, 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z46target_teams_nested_parallel_mixed_num_threadsi
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z46target_nested_teams_parallel_mixed_num_threadsi
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[THREADS_CMP1:%.*]] = icmp ult i32 8, [[THREADS_RIGHT1:%.*]]
// CHECK3: [[THREADS_SEL1:%.*]] = select i1 [[THREADS_CMP1]], i32 8, i32 [[THREADS_RIGHT1]]
// CHECK3: [[THREADS_DIM1:%.*]] = insertvalue [3 x i32] [i32 1, i32 0, i32 0], i32 [[THREADS_SEL1]], 1
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [[THREADS_DIM1]], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z37target_teams_nested_disabled_parallelv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z31target_nested_disabled_parallelv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z17target_simd_limitv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z24target_nested_simd_limitv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] [i32 1, i32 0, i32 0], ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 1, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z30target_teams_nested_simd_limitv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CHECK3-LABEL: define {{[^@]+}}@_Z30target_nested_teams_simd_limitv
// CHECK3: [[ARGS:%.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK3: [[TEAMS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 48
// CHECK3: store [3 x i32] zeroinitializer, ptr [[TEAMS_PTR]]
// CHECK3: [[THREADS_PTR:%.*]] = getelementptr inbounds{{.*}} i8, ptr [[ARGS]], i32 60
// CHECK3: store [3 x i32] [i32 1, i32 1, i32 0], ptr [[THREADS_PTR]]
// CHECK3: call i32 @__tgt_target_kernel({{.*}}i64 -1, i32 0, i32 1, {{.*}}ptr [[ARGS]])

// CPU target code uses the first dimension for its teams call.

// CHECK9-LABEL: define {{[^@]+}}@{{__omp_offloading_[0-9a-z]+_[0-9a-z]+}}__Z25one_dimensional_modifiersv_l{{[0-9]+}}
// CHECK9: call void @__kmpc_push_num_teams({{.*}}i32 3, i32 16)

// CHECK9-LABEL: define {{[^@]+}}@{{__omp_offloading_[0-9a-z]+_[0-9a-z]+}}__Z27target_teams_num_teams_onlyv_l{{[0-9]+}}
// CHECK9: call void @__kmpc_push_num_teams({{.*}}i32 2, i32 0)

// CPU target code uses the first dimension for its teams call.

// CHECK11-LABEL: define {{[^@]+}}@{{__omp_offloading_[0-9a-z]+_[0-9a-z]+}}__Z25one_dimensional_modifiersv_l{{[0-9]+}}
// CHECK11: call void @__kmpc_push_num_teams({{.*}}i32 3, i32 16)

// CHECK11-LABEL: define {{[^@]+}}@{{__omp_offloading_[0-9a-z]+_[0-9a-z]+}}__Z27target_teams_num_teams_onlyv_l{{[0-9]+}}
// CHECK11: call void @__kmpc_push_num_teams({{.*}}i32 2, i32 0)
