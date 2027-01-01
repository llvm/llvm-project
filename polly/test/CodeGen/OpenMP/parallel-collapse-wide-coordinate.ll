; RUN: opt %loadNPMPolly '-passes=polly-custom<codegen>' \
; RUN:   -plugin-arg=Polly,-polly-parallel -plugin-arg=Polly,-polly-omp-backend=GNU \
; RUN:   -plugin-arg=Polly,-polly-num-threads=12 -verify-each -S < %s \
; RUN:   | FileCheck %s --implicit-check-not='= urem' --implicit-check-not='= udiv'

; The middle loop's original coordinate needs more than the 32 bits used by
; the flat OpenMP counter.
;
; The IR below starts j at zero and guards the body with j >= base.
; The equivalent loop nest starts j directly at base.
; void wide_coordinate(int out[3][4][2]) {
;   const long long base = 1LL << 40;
;   for (int i = 0; i < 3; ++i)
;     for (long long j = base; j < base + 4; ++j)
;       for (int k = 0; k < 2; ++k)
;         out[i][j - base][k] = 0;
; }
;
; CHECK-LABEL: define void @wide_coordinate(
; CHECK: call void @GOMP_parallel_loop_runtime_start(ptr @wide_coordinate_polly_subfn, ptr {{[^,]+}}, i32 12, i32 0, i32 12, i32 1)

; Decode both coordinates in i32, then widen the middle coordinate before
; restoring its original lower bound. The quotient gives the outer coordinate.
; CHECK-LABEL: define internal void @wide_coordinate_polly_subfn(
; CHECK: %[[INDEX:[^ ]+]] = phi i32
; CHECK: %[[MIDDLE:[^ ]+]] = urem i32 %[[INDEX]], 4
; CHECK-NEXT: %[[OUTER:[^ ]+]] = udiv i32 %[[INDEX]], 4
; CHECK: zext i32 %[[MIDDLE]] to i64
; CHECK: add i64 {{%[^,]+}}, 1099511627776
; CHECK: zext i32 %[[OUTER]] to i64
; CHECK: store i32 0, ptr

target datalayout = "e-m:e-p:32:32-i64:64-n8:16:32-S128"
target triple = "i386-unknown-linux-gnu"

define void @wide_coordinate(ptr noalias %out) {
entry:
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %outer.latch ]
  %i.in.bounds = icmp slt i64 %i, 3
  br i1 %i.in.bounds, label %inner, label %exit

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner.latch ]
  %j.in.bounds = icmp slt i64 %j, 1099511627780
  br i1 %j.in.bounds, label %test, label %outer.latch

test:
  %in.slice = icmp sge i64 %j, 1099511627776
  br i1 %in.slice, label %k.header, label %inner.latch

k.header:
  %k = phi i64 [ 0, %test ], [ %k.next, %body ]
  %k.in.bounds = icmp slt i64 %k, 2
  br i1 %k.in.bounds, label %body, label %inner.latch

body:
  %column = sub nsw i64 %j, 1099511627776
  %dst = getelementptr inbounds [4 x [2 x i32]], ptr %out, i64 %i, i64 %column, i64 %k
  store i32 0, ptr %dst
  %k.next = add nuw nsw i64 %k, 1
  br label %k.header

inner.latch:
  %j.next = add nsw i64 %j, 1
  br label %inner

outer.latch:
  %i.next = add nsw i64 %i, 1
  br label %outer

exit:
  ret void
}
