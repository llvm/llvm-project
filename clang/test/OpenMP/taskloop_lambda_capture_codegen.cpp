// RUN: %clang_cc1 -verify -fopenmp -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=CHECK
// RUN: %clang_cc1 -verify -fopenmp -fblocks -DBLOCKS -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=BLOCKS
// expected-no-diagnostics

// A taskloop inside a lambda or a block uses a variable that the lambda or
// the block captures (https://github.com/llvm/llvm-project/issues/254115).

void bar(int);

#ifndef BLOCKS
// The captured variable is used in the loop bound. It is read through the
// lambda's capture to compute the loop bound and to fill the task.
// CHECK-LABEL: define internal void @"_ZZ6by_refiENK3$_0clEv"(
// CHECK:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// CHECK-NEXT:    call void @__kmpc_taskgroup(
// CHECK-NEXT:    [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// CHECK-NEXT:    [[N:%.*]] = load i32, ptr [[REF]], align 4
// CHECK-NEXT:    store i32 [[N]], ptr [[UB:%.*]], align 4
// CHECK-NEXT:    load i32, ptr [[UB]], align 4
// CHECK:         call ptr @__kmpc_omp_task_alloc(
// CHECK:         [[GEP2:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[REF2:%.*]] = load ptr, ptr [[GEP2]], align 8
// CHECK-NEXT:    [[N2:%.*]] = load i32, ptr [[REF2]], align 4
// CHECK-NEXT:    store i32 [[N2]], ptr {{%.*}}, align 8
// CHECK:         call void @__kmpc_taskloop(
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK-NEXT:    ret void
void by_ref(int n) {
  [&] {
#pragma omp taskloop
    for (int i = 0; i < n; ++i)
      bar(i);
  }();
}

// The same, captured by copy.
// CHECK-LABEL: define internal void @"_ZZ7by_copyiENK3$_0clEv"(
// CHECK:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// CHECK-NEXT:    call void @__kmpc_taskgroup(
// CHECK-NEXT:    [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[N:%.*]] = load i32, ptr [[GEP]], align 4
// CHECK-NEXT:    store i32 [[N]], ptr [[UB:%.*]], align 4
// CHECK-NEXT:    load i32, ptr [[UB]], align 4
// CHECK:         call void @__kmpc_taskloop(
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
void by_copy(int n) {
  [=] {
#pragma omp taskloop
    for (int i = 0; i < n; ++i)
      bar(i);
  }();
}

// No implicit taskgroup.
// CHECK-LABEL: define internal void @"_ZZ8no_groupiENK3$_0clEv"(
// CHECK-NOT:     call void @__kmpc_taskgroup(
// CHECK:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// CHECK-NEXT:    [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// CHECK-NEXT:    [[N:%.*]] = load i32, ptr [[REF]], align 4
// CHECK-NEXT:    store i32 [[N]], ptr [[UB:%.*]], align 4
// CHECK-NOT:     call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_taskloop(
// CHECK-NEXT:    ret void
void no_group(int n) {
  [&] {
#pragma omp taskloop nogroup
    for (int i = 0; i < n; ++i)
      bar(i);
  }();
}

// A combined construct.
// CHECK-LABEL: define internal void @"_ZZ6maskediENK3$_0clEv"(
// CHECK:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// CHECK-NEXT:    call i32 @__kmpc_masked(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK-NEXT:    [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// CHECK-NEXT:    [[N:%.*]] = load i32, ptr [[REF]], align 4
// CHECK-NEXT:    store i32 [[N]], ptr [[UB:%.*]], align 4
// CHECK:         call void @__kmpc_taskloop(
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK:         call void @__kmpc_end_masked(
void masked(int n) {
  [&] {
#pragma omp masked taskloop
    for (int i = 0; i < n; ++i)
      bar(i);
  }();
}

// The captured variable is used only in the loop body. It is read through
// the lambda's capture to fill the task.
// CHECK-LABEL: define internal void @"_ZZ7in_bodyiENK3$_0clEv"(
// CHECK:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// CHECK-NEXT:    call void @__kmpc_taskgroup(
// CHECK:         call ptr @__kmpc_omp_task_alloc(
// CHECK:         [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// CHECK-NEXT:    [[N:%.*]] = load i32, ptr [[REF]], align 4
// CHECK-NEXT:    store i32 [[N]], ptr {{%.*}}, align 8
// CHECK:         call void @__kmpc_taskloop(
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
void in_body(int n) {
  [&] {
#pragma omp taskloop
    for (int i = 0; i < 4; ++i)
      bar(n);
  }();
}

void bar2(int, int);

// The loop counters are lambda captures, and the inner bound uses the outer
// counter. The code that computes the loop bounds must use its own copy of
// the counter, not the variable the lambda captures.
// CHECK-LABEL: define internal void @"_ZZ8collapseiENK3$_0clEv"(
// CHECK:         [[TMP:%.*]] = alloca i32, align 4
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         store i32 0, ptr [[TMP]], align 4
// CHECK:         store i32 {{%.*}}, ptr [[TMP]], align 4
// CHECK:         store i32 {{%.*}}, ptr [[TMP]], align 4
// CHECK:         call void @__kmpc_taskloop(
void collapse(int n) {
  int i, j;
  [&] {
#pragma omp taskloop collapse(2)
    for (i = 0; i < n; ++i)
      for (j = i; j < n; ++j)
        bar2(i, j);
  }();
}

int main() {
  by_ref(4);
  by_copy(4);
  no_group(4);
  masked(4);
  in_body(4);
  collapse(4);
  return 0;
}
#else
// A block captures the variable used in the loop bound. It is read through
// the block's capture to compute the loop bound and to fill the task.
// BLOCKS-LABEL: define internal void @___Z8in_blocki_block_invoke(
// BLOCKS-SAME:    ptr noundef [[DESC:%.*]])
// BLOCKS:         call void @__kmpc_taskgroup(
// BLOCKS-NEXT:    [[CAP:%.*]] = getelementptr inbounds nuw i8, ptr [[DESC]], i64 32
// BLOCKS-NEXT:    [[N:%.*]] = load i32, ptr [[CAP]], align 8
// BLOCKS-NEXT:    store i32 [[N]], ptr [[UB:%.*]], align 4
// BLOCKS-NEXT:    load i32, ptr [[UB]], align 4
// BLOCKS:         call ptr @__kmpc_omp_task_alloc(
// BLOCKS:         [[CAP2:%.*]] = getelementptr inbounds nuw i8, ptr [[DESC]], i64 32
// BLOCKS-NEXT:    [[N2:%.*]] = load i32, ptr [[CAP2]], align 8
// BLOCKS-NEXT:    store i32 [[N2]], ptr {{%.*}}, align 8
// BLOCKS:         call void @__kmpc_taskloop(
// BLOCKS-NEXT:    call void @__kmpc_end_taskgroup(
void in_block(int n) {
  ^{
#pragma omp taskloop
    for (int i = 0; i < n; ++i)
      bar(i);
  }();
}

int main() {
  in_block(4);
  return 0;
}
#endif
