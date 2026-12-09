; RUN: opt -S -passes='loop-unroll<runtime>' -unroll-runtime-multi-exit \
; RUN:     -scev-cheap-expansion-budget=26 < %s | FileCheck %s
; RUN: opt -S -passes='loop-unroll<runtime>' -unroll-runtime-multi-exit \
; RUN:     -scev-cheap-expansion-budget=28 < %s | FileCheck %s --check-prefix=UNROLLED
;
; The trip count divides by a divisor that is not known non-zero, so expanding
; it also emits the umax clamp.  At this budget the clamped expansion must be
; costed as too expensive: the clamp is two more operations than the division
; alone, and a cost model that ignores it unrolls here.
target triple = "x86_64-unknown-linux-gnu"

define i32 @f(i32 %n, i32 %divisor) {
; CHECK-LABEL: define i32 @f(
; CHECK:       entry:
; CHECK-NEXT:    br label %[[LOOP:.*]]
; CHECK:       [[LOOP]]:
; CHECK-NEXT:    [[I:%.*]] = phi i32 [ 0, %entry ], [ [[NEXT:%.*]], %[[BODY:.*]] ]
; CHECK-NEXT:    [[ZERO:%.*]] = icmp eq i32 %divisor, 0
; CHECK-NEXT:    br i1 [[ZERO]], label %[[EXIT:.*]], label %[[BODY]]
; CHECK:       [[BODY]]:
; CHECK-NEXT:    [[NEXT]] = add i32 [[I]], 1
; CHECK-NEXT:    [[QUOTIENT:%.*]] = udiv i32 %n, %divisor
; CHECK-NEXT:    [[MORE:%.*]] = icmp ult i32 [[I]], [[QUOTIENT]]
; CHECK-NEXT:    br i1 [[MORE]], label %[[LOOP]], label %[[EXIT]]
; CHECK:       [[EXIT]]:
; CHECK-NEXT:    ret i32 0
; CHECK-NEXT:  }
; UNROLLED-LABEL: define i32 @f(
; UNROLLED:       entry:
; UNROLLED-NEXT:    [[CLAMPED:%.*]] = call i32 @llvm.umax.i32(i32 %divisor, i32 1)
; UNROLLED-NEXT:    [[QUOTIENT:%.*]] = udiv i32 %n, [[CLAMPED]]
; UNROLLED:         [[XTRAITER:%.*]] = and i32
; UNROLLED:         %unroll_iter = sub i32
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
