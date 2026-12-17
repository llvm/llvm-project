; RUN: opt -passes='function(loop(loop-rotate,loop-bound-split))' -S %s | FileCheck %s

; Check that the split bound remains in the same coordinate system as the
; rotated latch's strict comparison. In particular, the pre-loop bound must
; use %lim rather than the backedge-taken count %lim - 1.

; CHECK-LABEL: define i32 @signed_true_to_false(
; CHECK:       [[LIM:%.*]] = and i32 %n, 15
; CHECK-NEXT:  [[MID:%.*]] = and i32 %m, 15
; CHECK-NOT:   add nsw i32 [[LIM]], -1
; CHECK:       [[SPLIT_BOUND:%.*]] = add nuw nsw i32 [[MID]], 1
; CHECK-NEXT:  [[NEW_BOUND:%.*]] = call i32 @llvm.smin.i32(i32 [[SPLIT_BOUND]], i32 [[LIM]])
; CHECK:       br i1 true, label %then, label %else
; CHECK:       [[I_NEXT:%.*]] = add nuw nsw i32 [[I:%.*]], 1
; CHECK-NEXT:  [[PRE_CONTINUE:%.*]] = icmp slt i32 [[I_NEXT]], [[NEW_BOUND]]
; CHECK:       br i1 false, label %then.split, label %else.split
; CHECK:       [[POST_I_NEXT:%.*]] = add nuw nsw i32 [[POST_I:%.*]], 1
; CHECK-NEXT:  [[POST_CONTINUE:%.*]] = icmp slt i32 [[POST_I_NEXT]], [[LIM]]
define i32 @signed_true_to_false(i32 %n, i32 %m) {
entry:
  %lim = and i32 %n, 15
  %mid = and i32 %m, 15
  br label %loop

loop:
  %acc = phi i32 [ 1, %entry ], [ %acc.next, %latch ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %cmp = icmp slt i32 %i, %lim
  br i1 %cmp, label %body, label %exit

body:
  %cond = icmp sle i32 %i, %mid
  br i1 %cond, label %then, label %else

then:
  %mul = mul i32 %acc, 3
  %add = add i32 %mul, %i
  br label %latch

else:
  %mul5 = mul i32 %i, 5
  %xor = xor i32 %acc, %mul5
  br label %latch

latch:
  %acc.next = phi i32 [ %add, %then ], [ %xor, %else ]
  %i.next = add nuw nsw i32 %i, 1
  br label %loop

exit:
  ret i32 %acc
}

; Exercise the equivalent unsigned strict latch and an internal split point,
; for which both the pre-loop and post-loop are needed.

; CHECK-LABEL: define i32 @unsigned_true_to_false(
; CHECK:       [[U_LIM:%.*]] = and i32 %n, 15
; CHECK-NEXT:  [[U_MID:%.*]] = and i32 %m, 15
; CHECK-NOT:   add i32 [[U_LIM]], -1
; CHECK:       [[U_SPLIT_BOUND:%.*]] = add nuw nsw i32 [[U_MID]], 1
; CHECK-NEXT:  [[U_NEW_BOUND:%.*]] = call i32 @llvm.umin.i32(i32 [[U_SPLIT_BOUND]], i32 [[U_LIM]])
; CHECK:       [[U_I_NEXT:%.*]] = add nuw nsw i32 [[U_I:%.*]], 1
; CHECK-NEXT:  [[U_PRE_CONTINUE:%.*]] = icmp ult i32 [[U_I_NEXT]], [[U_NEW_BOUND]]
; CHECK:       [[U_POST_I_NEXT:%.*]] = add nuw nsw i32 [[U_POST_I:%.*]], 1
; CHECK-NEXT:  [[U_POST_CONTINUE:%.*]] = icmp ult i32 [[U_POST_I_NEXT]], [[U_LIM]]
define i32 @unsigned_true_to_false(i32 %n, i32 %m) {
entry:
  %lim = and i32 %n, 15
  %mid = and i32 %m, 15
  %nonempty = icmp ult i32 0, %lim
  br i1 %nonempty, label %loop, label %exit

loop:
  %acc = phi i32 [ 1, %entry ], [ %acc.next, %latch ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %cond = icmp ule i32 %i, %mid
  br i1 %cond, label %then, label %else

then:
  %add = add i32 %acc, %i
  br label %latch

else:
  %xor = xor i32 %acc, %i
  br label %latch

latch:
  %acc.next = phi i32 [ %add, %then ], [ %xor, %else ]
  %i.next = add nuw nsw i32 %i, 1
  %continue = icmp ult i32 %i.next, %lim
  br i1 %continue, label %loop, label %exit

exit:
  %result = phi i32 [ 1, %entry ], [ %acc.next, %latch ]
  ret i32 %result
}

; A false-to-true condition is not currently supported and must be left
; unchanged.

; CHECK-LABEL: define i32 @negative_false_to_true(
; CHECK-NOT:   @llvm.smin
; CHECK-NOT:   br i1 true
; CHECK-NOT:   br i1 false
; CHECK:       [[RETAINED_COND:%.*]] = icmp sge i32 %{{.*}}, %mid
; CHECK-NEXT:  br i1 [[RETAINED_COND]], label %then, label %else
define i32 @negative_false_to_true(i32 %lim, i32 %mid) {
entry:
  %nonempty = icmp sgt i32 %lim, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %acc = phi i32 [ 1, %entry ], [ %acc.next, %latch ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %cond = icmp sge i32 %i, %mid
  br i1 %cond, label %then, label %else

then:
  %add = add i32 %acc, %i
  br label %latch

else:
  %xor = xor i32 %acc, %i
  br label %latch

latch:
  %acc.next = phi i32 [ %add, %then ], [ %xor, %else ]
  %i.next = add nuw nsw i32 %i, 1
  %continue = icmp slt i32 %i.next, %lim
  br i1 %continue, label %loop, label %exit

exit:
  %result = phi i32 [ 1, %entry ], [ %acc.next, %latch ]
  ret i32 %result
}
