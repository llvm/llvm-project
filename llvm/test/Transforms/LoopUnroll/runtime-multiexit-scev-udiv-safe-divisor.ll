; RUN: opt -S -passes='loop-unroll<runtime>' -unroll-runtime-multi-exit \
; RUN:     -unroll-count=4 < %s | FileCheck %s
;
; The latch exit count is (%n /u %divisor), and %divisor is only guarded
; non-zero in the loop header. Expanding the trip count in the preheader runs
; that division before the guard, so it must be expanded with a clamped divisor:
; a bare `udiv %n, %divisor` there is immediate UB for %divisor == 0 even though
; the source loop exits on its very first iteration.

define i32 @guarded_in_loop(i32 %n, i32 %divisor) {
; CHECK-LABEL: define i32 @guarded_in_loop(
; CHECK:       entry:
; CHECK-NEXT:    [[SAFE_DIVISOR:%.*]] = call i32 @llvm.umax.i32(i32 %divisor, i32 1)
; CHECK-NEXT:    [[QUOTIENT:%.*]] = udiv i32 %n, [[SAFE_DIVISOR]]
; CHECK-NOT:   udiv i32 %n, %divisor
; CHECK:       [[LOOP:.*]]:
; CHECK:         [[ZERO:%.*]] = icmp eq i32 %divisor, 0
; CHECK:         udiv i32 %n, %divisor
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %zero = icmp eq i32 %divisor, 0
  br i1 %zero, label %exit, label %body

body:
  %next = add i32 %i, 1
  %quotient = udiv i32 %n, %divisor
  %more = icmp ult i32 %i, %quotient
  br i1 %more, label %loop, label %exit

exit:
  ret i32 0
}

; A divisor that is a non-zero constant needs no clamp: the expansion must stay
; a plain shift, and must not grow a umax/freeze pair.
define i32 @constant_divisor(i32 %n) {
; CHECK-LABEL: define i32 @constant_divisor(
; CHECK:       entry:
; CHECK-NEXT:    [[QUOTIENT:%.*]] = lshr i32 %n, 2
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  br label %latch

latch:
  %next = add i32 %i, 1
  %quotient = udiv i32 %n, 4
  %more = icmp ult i32 %i, %quotient
  br i1 %more, label %loop, label %exit

exit:
  ret i32 0
}

; The divisor may also be poison rather than zero. The guard here leaves the
; loop before the division, so the source is defined even when %pd is poison,
; and the expansion has to freeze %pd before clamping it.
define i32 @poison_divisor(i32 %n, i32 %start, i32 %guard, i32 %pd) {
; CHECK-LABEL: define i32 @poison_divisor(
; CHECK:       entry:
; CHECK-NEXT:    [[FROZEN:%.*]] = freeze i32 %pd
; CHECK-NEXT:    [[CLAMPED:%.*]] = call i32 @llvm.umax.i32(i32 [[FROZEN]], i32 1)
; CHECK-NEXT:    [[QUOTIENT:%.*]] = udiv i32 %n, [[CLAMPED]]
; CHECK-NOT:   udiv i32 %n, %pd
; CHECK:       [[LOOP:.*]]:
entry:
  br label %loop

loop:
  %i = phi i32 [ %start, %entry ], [ %next, %body ]
  %c = icmp ult i32 %i, %guard
  br i1 %c, label %body, label %exit

body:
  %next = add i32 %i, 1
  %quotient = udiv i32 %n, %pd
  %more = icmp ult i32 %i, %quotient
  br i1 %more, label %loop, label %exit

exit:
  ret i32 0
}
