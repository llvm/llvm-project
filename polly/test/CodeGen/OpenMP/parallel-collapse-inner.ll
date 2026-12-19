; DEFINE: %{codegen} = opt %loadNPMPolly '-passes=polly-custom<codegen>' \
; DEFINE:   -plugin-arg=Polly,-polly-parallel -plugin-arg=Polly,-polly-num-threads=28 \
; DEFINE:   -verify-each -S
; DEFINE: %{check} = FileCheck %s --implicit-check-not='= urem' --implicit-check-not='= udiv'
; RUN: %{codegen} -plugin-arg=Polly,-polly-omp-backend=LLVM < %s \
; RUN:   | %{check} --check-prefix=DEFAULT -DOPENMP_START=__kmpc_fork_call
; RUN: %{codegen} -plugin-arg=Polly,-polly-omp-backend=LLVM \
; RUN:   -plugin-arg=Polly,-polly-parallel-force < %s \
; RUN:   | %{check} --check-prefix=FORCED -DOPENMP_START=__kmpc_fork_call
; RUN: %{codegen} -plugin-arg=Polly,-polly-omp-backend=GNU < %s \
; RUN:   | %{check} --check-prefix=DEFAULT -DOPENMP_START=GOMP_parallel_loop_runtime_start
; RUN: %{codegen} -plugin-arg=Polly,-polly-omp-backend=GNU \
; RUN:   -plugin-arg=Polly,-polly-parallel-force < %s \
; RUN:   | %{check} --check-prefix=FORCED -DOPENMP_START=GOMP_parallel_loop_runtime_start

; This strided nest has four outer iterations and seven inner iterations. The
; flag lets Polly include the innermost loop in the worksharing iteration space.
;
; void strided(int out[restrict 8][32], const int in[restrict 8][32]) {
;   for (int i = -3; i < 5; i += 2)
;     for (int j = 7; j < 26; j += 3)
;       out[i + 3][j] = in[i + 3][j] + 13;
; }

; DEFAULT-LABEL: define void @strided(
; DEFAULT: call void {{.*}}@[[OPENMP_START]]({{.*}} @strided_polly_subfn, {{.*}}i64 0, i64 4, i64 1{{[,)]}}
; FORCED-LABEL: define void @strided(
; FORCED: call void {{.*}}@[[OPENMP_START]]({{.*}} @strided_polly_subfn, {{.*}}i64 0, i64 28, i64 1{{[,)]}}

; DEFAULT-LABEL: define internal void @strided_polly_subfn(
; DEFAULT: %[[INNER:[^ ]+]] = phi i64 [ 0,
; DEFAULT: %[[INNER_NEXT:[^ ]+]] = add nsw i64 %[[INNER]], 1
; DEFAULT: icmp sle i64 %[[INNER_NEXT]], 6

; FORCED-LABEL: define internal void @strided_polly_subfn(
; FORCED: %[[INDEX:[^ ]+]] = phi i64
; FORCED: %[[INNER:[^ ]+]] = urem i64 %[[INDEX]], 7
; FORCED-NEXT: %[[OUTER:[^ ]+]] = udiv i64 %[[INDEX]], 7
; FORCED-NOT: phi i64
; FORCED: store i32 %{{[^,]+}}, ptr

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @strided(ptr noalias %out, ptr noalias %in) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ -3, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, 5
  br i1 %i.in.bounds, label %j.header, label %exit

j.header:
  %j = phi i64 [ 7, %i.header ], [ %j.next, %body ]
  %j.in.bounds = icmp slt i64 %j, 26
  br i1 %j.in.bounds, label %body, label %i.latch

body:
  %row = add nsw i64 %i, 3
  %src = getelementptr inbounds [32 x i32], ptr %in, i64 %row, i64 %j
  %dst = getelementptr inbounds [32 x i32], ptr %out, i64 %row, i64 %j
  %input = load i32, ptr %src, align 4
  %result = add nsw i32 %input, 13
  store i32 %result, ptr %dst, align 4
  %j.next = add nsw i64 %j, 3
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 2
  br label %i.header

exit:
  ret void
}
