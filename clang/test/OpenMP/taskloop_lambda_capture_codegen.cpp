// RUN: %clang_cc1 -verify -fopenmp -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=CHECK
// RUN: %clang_cc1 -verify -fopenmp -fblocks -DBLOCKS -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=BLOCKS
// RUN: %clang_cc1 -verify -fopenmp-simd -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=SIMD --implicit-check-not=__kmpc
// RUN: %clang_cc1 -verify -fopenmp-simd -fblocks -DBLOCKS -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=BLOCKS-SIMD --implicit-check-not=__kmpc
// expected-no-diagnostics

// A taskloop inside a lambda or a block uses a variable that the lambda or
// the block captures (https://github.com/llvm/llvm-project/issues/254115),
// with -fopenmp and with -fopenmp-simd.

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
//
// SIMD-LABEL: define internal void @"_ZZ6by_refiENK3$_0clEv"(
// SIMD:         [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr {{%.*}}, i64 0
// SIMD-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// SIMD:         [[N:%.*]] = load i32, ptr [[REF]], align 4
// SIMD-NEXT:    icmp slt i32 {{%.*}}, [[N]]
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

// A task in a lambda uses a captured variable.
// CHECK-LABEL: define internal void @"_ZZ14task_in_lambdaiENK3$_0clEv"(
// CHECK:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// CHECK:         [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// CHECK-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// CHECK-NEXT:    [[N:%.*]] = load i32, ptr [[REF]], align 4
// CHECK-NEXT:    store i32 [[N]], ptr {{%.*}}, align 8
// CHECK:         call i32 @__kmpc_omp_task(
//
// SIMD-LABEL: define internal void @"_ZZ14task_in_lambdaiENK3$_0clEv"(
// SIMD:         [[GEP:%.*]] = getelementptr inbounds nuw i8, ptr {{%.*}}, i64 0
// SIMD-NEXT:    [[REF:%.*]] = load ptr, ptr [[GEP]], align 8
// SIMD-NEXT:    [[N:%.*]] = load i32, ptr [[REF]], align 4
// SIMD-NEXT:    call void @_Z3bari(i32 noundef [[N]])
void task_in_lambda(int n) {
  [&] {
#pragma omp task
    bar(n);
  }();
}

// The loop counter is a lambda capture. In simd-only mode the loop updates
// it through the capture.
// CHECK-LABEL: define internal void @"_ZZ7counteriENK3$_0clEv"(
// CHECK:         call void @__kmpc_taskloop(
//
// SIMD-LABEL: define internal void @"_ZZ7counteriENK3$_0clEv"(
// SIMD:         [[IGEP:%.*]] = getelementptr inbounds nuw i8, ptr {{%.*}}, i64 0
// SIMD-NEXT:    [[I:%.*]] = load ptr, ptr [[IGEP]], align 8
// SIMD-NEXT:    store i32 0, ptr [[I]], align 4
// SIMD:         store i32 {{%.*}}, ptr [[I]], align 4
void counter(int n) {
  int i;
  [&] {
#pragma omp taskloop
    for (i = 0; i < n; ++i)
      bar(i);
  }();
}

// private and lastprivate of lambda captures. In simd-only mode p has a
// private copy and l is updated through the capture.
// CHECK-LABEL: define internal void @"_ZZ8privatesiENK3$_0clEv"(
// CHECK:         call void @__kmpc_taskloop(
//
// SIMD-LABEL: define internal void @"_ZZ8privatesiENK3$_0clEv"(
// SIMD:         [[P:%.*]] = alloca i32, align 4
// SIMD:         [[LGEP:%.*]] = getelementptr inbounds nuw i8, ptr {{%.*}}, i64 8
// SIMD-NEXT:    [[L:%.*]] = load ptr, ptr [[LGEP]], align 8
// SIMD:         store i32 {{%.*}}, ptr [[P]], align 4
// SIMD-NEXT:    [[PV:%.*]] = load i32, ptr [[P]], align 4
// SIMD-NEXT:    store i32 [[PV]], ptr [[L]], align 4
void privates(int n) {
  int p = 1, l = 2;
  [&] {
#pragma omp taskloop private(p) lastprivate(l)
    for (int i = 0; i < n; ++i) {
      p = i;
      l = p;
    }
  }();
  bar(l);
}

// firstprivate of a static local in a lambda. In simd-only mode the static
// itself is updated.
// CHECK-LABEL: define internal void @"_ZZ16static_in_lambdavENK3$_0clEv"(
// CHECK:         call void @__kmpc_taskloop(
//
// SIMD-LABEL: define internal void @"_ZZ16static_in_lambdavENK3$_0clEv"(
// SIMD:         store i32 11, ptr @_ZZ16static_in_lambdavE2sv, align 4
void static_in_lambda() {
  static int sv;
  [&] {
#pragma omp taskloop firstprivate(sv)
    for (int i = 0; i < 4; ++i)
      sv = 11;
  }();
}

int main() {
  by_ref(4);
  by_copy(4);
  no_group(4);
  masked(4);
  in_body(4);
  collapse(4);
  task_in_lambda(4);
  counter(4);
  privates(4);
  static_in_lambda();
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
//
// BLOCKS-SIMD-LABEL: define internal void @___Z8in_blocki_block_invoke(
// BLOCKS-SIMD:         [[CAP:%.*]] = getelementptr inbounds nuw i8, ptr {{%.*}}, i64 32
// BLOCKS-SIMD:         [[N:%.*]] = load i32, ptr [[CAP]], align 8
// BLOCKS-SIMD-NEXT:    icmp slt i32 {{%.*}}, [[N]]
void in_block(int n) {
  ^{
#pragma omp taskloop
    for (int i = 0; i < n; ++i)
      bar(i);
  }();
}

// firstprivate of a static local in a block. A block uses a static local
// directly, so in simd-only mode the static itself is updated.
// BLOCKS-LABEL: define internal void @___Z15static_in_blockv_block_invoke(
// BLOCKS:         call void @__kmpc_taskloop(
//
// BLOCKS-SIMD-LABEL: define internal void @___Z15static_in_blockv_block_invoke(
// BLOCKS-SIMD:         store i32 11, ptr @_ZZ15static_in_blockvE2sv, align 4
void static_in_block() {
  static int sv;
  ^{
#pragma omp taskloop firstprivate(sv)
    for (int i = 0; i < 4; ++i)
      sv = 11;
  }();
}

int main() {
  in_block(4);
  static_in_block();
  return 0;
}
#endif
