; Collapse only the prefix of independent, constant-bound loops needed to
; supply the requested OpenMP team. Enable innermost loop parallelization
; so the thread count and dependence checks determine where to stop.
; A zero thread count leaves the team size to the runtime.
;
; DEFINE: %{codegen} = opt %loadNPMPolly '-passes=polly-custom<codegen>' \
; DEFINE:   -plugin-arg=Polly,-polly-parallel -plugin-arg=Polly,-polly-parallel-force \
; DEFINE:   -verify-each -S
; DEFINE: %{llvm-backend} = -plugin-arg=Polly,-polly-omp-backend=LLVM
; DEFINE: %{check-llvm} = FileCheck %s -DOPENMP_START=__kmpc_fork_call
; RUN: %{codegen} %{llvm-backend} -plugin-arg=Polly,-polly-num-threads=0 < %s \
; RUN:   | %{check-llvm} --check-prefixes=COMMON,SMALL
; RUN: %{codegen} %{llvm-backend} -plugin-arg=Polly,-polly-num-threads=1 < %s \
; RUN:   | %{check-llvm} --check-prefixes=COMMON,SMALL
; RUN: %{codegen} %{llvm-backend} -plugin-arg=Polly,-polly-num-threads=4 < %s \
; RUN:   | %{check-llvm} --check-prefixes=COMMON,SMALL
; RUN: %{codegen} %{llvm-backend} -plugin-arg=Polly,-polly-num-threads=16 < %s \
; RUN:   | %{check-llvm} --check-prefixes=COMMON,MEDIUM
; RUN: %{codegen} %{llvm-backend} -plugin-arg=Polly,-polly-num-threads=64 < %s > %t
; RUN: %{check-llvm} --check-prefixes=COMMON,LARGE < %t
; RUN: FileCheck %s --check-prefix=DECODE < %t
; RUN: %{codegen} %{llvm-backend} -plugin-arg=Polly,-polly-num-threads=256 < %s > %t
; RUN: %{check-llvm} --check-prefixes=COMMON,LARGE < %t
; RUN: FileCheck %s --check-prefix=DECODE < %t
; RUN: %{codegen} -plugin-arg=Polly,-polly-omp-backend=GNU \
; RUN:   -plugin-arg=Polly,-polly-num-threads=64 < %s > %t
; RUN: FileCheck %s -DOPENMP_START=GOMP_parallel_loop_runtime_start \
; RUN:   --check-prefixes=COMMON,LARGE < %t
; RUN: FileCheck %s --check-prefix=DECODE < %t

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; A 4 x 4 x 8 independent nest stops at 4, 16, or 128 work items.
;
; void cube(int out[restrict 4][4][8], const int in[restrict 4][4][8]) {
;   for (int i = 0; i < 4; ++i)
;     for (int j = 0; j < 4; ++j)
;       for (int k = 0; k < 8; ++k)
;         out[i][j][k] = in[i][j][k] + 3;
; }
;
; COMMON-LABEL: define {{.*}}@cube(
; SMALL: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 4, i64 1{{[,)]}}
; MEDIUM: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 16, i64 1{{[,)]}}
; LARGE: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 128, i64 1{{[,)]}}
;
; DECODE-LABEL: define internal void @cube_polly_subfn(
; DECODE: %[[INDEX:[^ ]+]] = phi i64
; DECODE: %[[INNER:[^ ]+]] = urem i64 %[[INDEX]], 8
; DECODE-NEXT: %[[OUTER_MIDDLE:[^ ]+]] = udiv i64 %[[INDEX]], 8
; DECODE: %[[MIDDLE:[^ ]+]] = urem i64 %[[OUTER_MIDDLE]], 4
; DECODE-NEXT: %[[OUTER:[^ ]+]] = udiv i64 %[[OUTER_MIDDLE]], 4
define void @cube(ptr noalias %out, ptr noalias %in) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, 4
  br i1 %i.in.bounds, label %j.header, label %exit

j.header:
  %j = phi i64 [ 0, %i.header ], [ %j.next, %j.latch ]
  %j.in.bounds = icmp slt i64 %j, 4
  br i1 %j.in.bounds, label %k.header, label %i.latch

k.header:
  %k = phi i64 [ 0, %j.header ], [ %k.next, %body ]
  %k.in.bounds = icmp slt i64 %k, 8
  br i1 %k.in.bounds, label %body, label %j.latch

body:
  %src = getelementptr inbounds [4 x [8 x i32]], ptr %in, i64 %i, i64 %j, i64 %k
  %dst = getelementptr inbounds [4 x [8 x i32]], ptr %out, i64 %i, i64 %j, i64 %k
  %input = load i32, ptr %src, align 4
  %result = add nsw i32 %input, 3
  store i32 %result, ptr %dst, align 4
  %k.next = add nsw i64 %k, 1
  br label %k.header

j.latch:
  %j.next = add nsw i64 %j, 1
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 1
  br label %i.header

exit:
  ret void
}

; Stop at the dependent middle loop, even though the inner loop is parallel.
;
; void dependent_middle(int out[restrict 4][4][8], const int in[restrict 8]) {
;   for (int i = 0; i < 4; ++i)
;     for (int j = 1; j < 4; ++j)
;       for (int k = 0; k < 8; ++k)
;         out[i][j][k] = out[i][j - 1][k] + in[k];
; }
;
; COMMON-LABEL: define {{.*}}@dependent_middle(
; COMMON: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 4, i64 1{{[,)]}}
define void @dependent_middle(ptr noalias %out, ptr noalias %in) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, 4
  br i1 %i.in.bounds, label %j.header, label %exit

j.header:
  %j = phi i64 [ 1, %i.header ], [ %j.next, %j.latch ]
  %j.in.bounds = icmp slt i64 %j, 4
  br i1 %j.in.bounds, label %k.header, label %i.latch

k.header:
  %k = phi i64 [ 0, %j.header ], [ %k.next, %body ]
  %k.in.bounds = icmp slt i64 %k, 8
  br i1 %k.in.bounds, label %body, label %j.latch

body:
  %previous.j = sub nsw i64 %j, 1
  %previous = getelementptr inbounds [4 x [8 x i32]], ptr %out, i64 %i, i64 %previous.j, i64 %k
  %src = getelementptr inbounds i32, ptr %in, i64 %k
  %dst = getelementptr inbounds [4 x [8 x i32]], ptr %out, i64 %i, i64 %j, i64 %k
  %carried = load i32, ptr %previous, align 4
  %input = load i32, ptr %src, align 4
  %result = add nsw i32 %carried, %input
  store i32 %result, ptr %dst, align 4
  %k.next = add nsw i64 %k, 1
  br label %k.header

j.latch:
  %j.next = add nsw i64 %j, 1
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 1
  br label %i.header

exit:
  ret void
}

; A reduction-parallel loop also terminates the collapsed prefix.
;
; void reduction_middle(int out[restrict 4][8], const int in[restrict 4][8]) {
;   for (int i = 0; i < 4; ++i)
;     for (int j = 0; j < 4; ++j)
;       for (int k = 0; k < 8; ++k)
;         out[i][k] += in[j][k];
; }
;
; COMMON-LABEL: define {{.*}}@reduction_middle(
; COMMON: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 4, i64 1{{[,)]}}
define void @reduction_middle(ptr noalias %out, ptr noalias %in) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, 4
  br i1 %i.in.bounds, label %j.header, label %exit

j.header:
  %j = phi i64 [ 0, %i.header ], [ %j.next, %j.latch ]
  %j.in.bounds = icmp slt i64 %j, 4
  br i1 %j.in.bounds, label %k.header, label %i.latch

k.header:
  %k = phi i64 [ 0, %j.header ], [ %k.next, %body ]
  %k.in.bounds = icmp slt i64 %k, 8
  br i1 %k.in.bounds, label %body, label %j.latch

body:
  %src = getelementptr inbounds [8 x i32], ptr %in, i64 %j, i64 %k
  %dst = getelementptr inbounds [8 x i32], ptr %out, i64 %i, i64 %k
  %input = load i32, ptr %src, align 4
  %accumulator = load i32, ptr %dst, align 4
  %sum = add nsw i32 %accumulator, %input
  store i32 %sum, ptr %dst, align 4
  %k.next = add nsw i64 %k, 1
  br label %k.header

j.latch:
  %j.next = add nsw i64 %j, 1
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 1
  br label %i.header

exit:
  ret void
}

; Preserve statements between loops.
;
; void imperfect(int *restrict out, const int *restrict in) {
;   for (int i = 0; i < 4; ++i) {
;     out[i + 64] = in[i];
;     for (int j = 0; j < 4; ++j)
;       out[4 * i + j] = in[4 * i + j] + 7;
;   }
; }
;
; COMMON-LABEL: define {{.*}}@imperfect(
; COMMON: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 4, i64 1{{[,)]}}
define void @imperfect(ptr noalias %out, ptr noalias %in) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, 4
  br i1 %i.in.bounds, label %before.j, label %exit

before.j:
  %extra.index = add nsw i64 %i, 64
  %extra.src = getelementptr inbounds i32, ptr %in, i64 %i
  %extra.dst = getelementptr inbounds i32, ptr %out, i64 %extra.index
  %extra.value = load i32, ptr %extra.src, align 4
  store i32 %extra.value, ptr %extra.dst, align 4
  br label %j.header

j.header:
  %j = phi i64 [ 0, %before.j ], [ %j.next, %body ]
  %j.in.bounds = icmp slt i64 %j, 4
  br i1 %j.in.bounds, label %body, label %i.latch

body:
  %src = getelementptr inbounds [4 x i32], ptr %in, i64 %i, i64 %j
  %dst = getelementptr inbounds [4 x i32], ptr %out, i64 %i, i64 %j
  %input = load i32, ptr %src, align 4
  %result = add nsw i32 %input, 7
  store i32 %result, ptr %dst, align 4
  %j.next = add nsw i64 %j, 1
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 1
  br label %i.header

exit:
  ret void
}

; A runtime-dependent outer trip count retains its original bounds.
;
; void dynamic(int out[restrict][4], const int in[restrict][4], long long n) {
;   for (long long i = 0; i < n; ++i)
;     for (int j = 0; j < 4; ++j)
;       out[i][j] = in[i][j] + 11;
; }
;
; COMMON-LABEL: define {{.*}}@dynamic(
; COMMON: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 %{{[^,]+}}, i64 1{{[,)]}}
define void @dynamic(ptr noalias %out, ptr noalias %in, i64 %n) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, %n
  br i1 %i.in.bounds, label %j.header, label %exit

j.header:
  %j = phi i64 [ 0, %i.header ], [ %j.next, %body ]
  %j.in.bounds = icmp slt i64 %j, 4
  br i1 %j.in.bounds, label %body, label %i.latch

body:
  %src = getelementptr inbounds [4 x i32], ptr %in, i64 %i, i64 %j
  %dst = getelementptr inbounds [4 x i32], ptr %out, i64 %i, i64 %j
  %input = load i32, ptr %src, align 4
  %result = add nsw i32 %input, 11
  store i32 %result, ptr %dst, align 4
  %j.next = add nsw i64 %j, 1
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 1
  br label %i.header

exit:
  ret void
}

; Retain a collapsed 4 x 4 prefix when a deeper loop carries dependences.
;
; void partial(int out[restrict 4][4][8], const int in[restrict 8]) {
;   for (int i = 0; i < 4; ++i)
;     for (int j = 0; j < 4; ++j)
;       for (int k = 1; k < 8; ++k)
;         out[i][j][k] = out[i][j][k - 1] + in[k];
; }
;
; COMMON-LABEL: define {{.*}}@partial(
; SMALL: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 4, i64 1{{[,)]}}
; MEDIUM: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 16, i64 1{{[,)]}}
; LARGE: call void {{.*}}@[[OPENMP_START]]({{.*}}i64 0, i64 16, i64 1{{[,)]}}
define void @partial(ptr noalias %out, ptr noalias %in) {
entry:
  br label %i.header

i.header:
  %i = phi i64 [ 0, %entry ], [ %i.next, %i.latch ]
  %i.in.bounds = icmp slt i64 %i, 4
  br i1 %i.in.bounds, label %j.header, label %exit

j.header:
  %j = phi i64 [ 0, %i.header ], [ %j.next, %j.latch ]
  %j.in.bounds = icmp slt i64 %j, 4
  br i1 %j.in.bounds, label %k.header, label %i.latch

k.header:
  %k = phi i64 [ 1, %j.header ], [ %k.next, %body ]
  %k.in.bounds = icmp slt i64 %k, 8
  br i1 %k.in.bounds, label %body, label %j.latch

body:
  %previous.k = sub nsw i64 %k, 1
  %previous = getelementptr inbounds [4 x [8 x i32]], ptr %out, i64 %i, i64 %j, i64 %previous.k
  %src = getelementptr inbounds i32, ptr %in, i64 %k
  %dst = getelementptr inbounds [4 x [8 x i32]], ptr %out, i64 %i, i64 %j, i64 %k
  %carried = load i32, ptr %previous, align 4
  %input = load i32, ptr %src, align 4
  %result = add nsw i32 %carried, %input
  store i32 %result, ptr %dst, align 4
  %k.next = add nsw i64 %k, 1
  br label %k.header

j.latch:
  %j.next = add nsw i64 %j, 1
  br label %j.header

i.latch:
  %i.next = add nsw i64 %i, 1
  br label %i.header

exit:
  ret void
}
