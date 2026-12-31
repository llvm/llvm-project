// Test host codegen for OpenMP 5.2+ `if` clause on `target teams`.
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -x c++ -triple x86_64-unknown-linux-gnu -fopenmp-targets=x86_64-pc-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=OMP52
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 -x c++ -triple x86_64-unknown-linux-gnu -fopenmp-targets=x86_64-pc-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=OMP51
// expected-no-diagnostics

#if _OPENMP >= 202111
// OMP52-LABEL: define dso_local void @{{.*}}test_if_false{{.*}}(
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 1, i32 0,
void test_if_false() {
#pragma omp target teams if(teams: 0)
  {}
}

// OMP52-LABEL: define dso_local void @{{.*}}test_if_true{{.*}}(
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 0, i32 0,
void test_if_true() {
#pragma omp target teams if(teams: 1)
  {}
}

// OMP52-LABEL: define dso_local void @{{.*}}test_if_dynamic_num_teams{{.*}}(
// OMP52: %[[NUM_TEAMS:.*]] = select i1 %{{.*}}, i32 8, i32 1
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 %[[NUM_TEAMS]], i32 0,
void test_if_dynamic_num_teams(int cond) {
#pragma omp target teams if(teams: cond) num_teams(8)
  {}
}
#endif

// OMP52-LABEL: define dso_local void @{{.*}}test_if_unmodified{{.*}}(
// OMP52: br i1 %{{.*}}, label %[[THEN:.*]], label %[[ELSE:.*]]
// OMP52: [[THEN]]:
// OMP52-NOT: select
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 0, i32 0,
// OMP52-LABEL: define internal void @__omp_offloading_{{.*}}test_if_unmodified{{.*}}(
// OMP52: omp_if.else:
// OMP52: call void @__kmpc_push_num_teams(ptr @{{.*}}, i32 %{{.*}}, i32 1, i32 0)
// OMP51-LABEL: define dso_local void @{{.*}}test_if_unmodified{{.*}}(
// OMP51: br i1 %{{.*}}, label %[[THEN51:.*]], label %{{.*}}
// OMP51: [[THEN51]]:
// OMP51-NOT: select
// OMP51: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 0, i32 0,
void test_if_unmodified(int cond) {
#pragma omp target teams if(cond)
  {}
}

#if _OPENMP >= 202111
// OMP52-LABEL: define dso_local void @{{.*}}test_nested_target_teams{{.*}}(
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 1, i32 0,
void test_nested_target_teams() {
#pragma omp target
#pragma omp teams if(teams: 0)
  {}
}

// OMP52-LABEL: define dso_local void @{{.*}}test_nested_target_teams_dynamic_if{{.*}}(
// OMP52: %[[NUM_TEAMS_NESTED:.*]] = select i1 %{{.*}}, i32 0, i32 1
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 %[[NUM_TEAMS_NESTED]], i32 0,
void test_nested_target_teams_dynamic_if(int cond) {
#pragma omp target
#pragma omp teams if(cond)
  {}
}

// OMP52-LABEL: define dso_local void @{{.*}}test_nested_target_teams_dynamic_if_mod{{.*}}(
// OMP52: %[[NUM_TEAMS_NESTED_MOD:.*]] = select i1 %{{.*}}, i32 0, i32 1
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 %[[NUM_TEAMS_NESTED_MOD]], i32 0,
void test_nested_target_teams_dynamic_if_mod(int cond) {
#pragma omp target
#pragma omp teams if(teams: cond)
  {}
}

// OMP52-LABEL: define dso_local void @{{.*}}test_combined_parallel_teams_if{{.*}}(
// OMP52: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 1, i32 1,
void test_combined_parallel_teams_if() {
#pragma omp target teams distribute parallel for if(parallel: 0) if(teams: 0)
  for (int i = 0; i < 100; ++i)
    ;
}
#endif
