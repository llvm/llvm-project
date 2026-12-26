; RUN: opt -passes=loop-bound-split -verify-each -S < %s | FileCheck %s
; RUN: opt -passes=forceattrs,loop-bound-split -force-attribute=different_steps:optsize \
; RUN:   -S < %s | FileCheck %s --check-prefix=SIZE

; The first ten iterations add 3, the remaining ten add 100 (#252795).
; The pre-loop takes nine backedges, independent of the bound on %j.
define i32 @different_steps() {
; SIZE-LABEL: @different_steps(
; SIZE:       br i1 %cond, label %then, label %else
; SIZE:       br i1 %cont, label %loop, label %exit
;
; CHECK-LABEL: @different_steps(
; CHECK:       br i1 true, label %then, label %else
; CHECK:       [[CONT:%.*]] = icmp ne i32 %i, 9
; CHECK-NEXT:  br i1 [[CONT]], label %loop,
; CHECK:       %acc.lcssa = phi i32 [ %sum, %latch ]
; CHECK-NEXT:  br i1 true, label %loop.split.preheader, label %exit
; CHECK:       %acc.split = phi i32 {{.*}}[ %acc.lcssa,
; CHECK:       br i1 false, label %then.split, label %else.split
; CHECK:       icmp ult i32 %i.next.split, 20
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %sum, %latch ]
  %cond = icmp ult i32 %j, 40
  br i1 %cond, label %then, label %else
then:
  %a = add i32 %acc, 3
  br label %latch
else:
  %b = add i32 %acc, 100
  br label %latch
latch:
  %sum = phi i32 [ %a, %then ], [ %b, %else ]
  %i.next = add nuw nsw i32 %i, 1
  %j.next = add nuw nsw i32 %j, 4
  %cont = icmp ult i32 %i.next, 20
  br i1 %cont, label %loop, label %exit
exit:
  ret i32 %sum
}

; The candidate becomes true again when %j wraps on iteration four.
define void @wrap() {
; CHECK-LABEL: @wrap(
; CHECK:       br i1 %cond, label %then, label %else
; CHECK-NOT:   br i1 false,
; CHECK:       ret void
entry:
  br label %loop
loop:
  %i = phi i8 [ 0, %entry ], [ %next, %latch ]
  %j = phi i8 [ 0, %entry ], [ %j.next, %latch ]
  %cond = icmp ult i8 %j, 1
  br i1 %cond, label %then, label %else
then:
  call void @foo()
  br label %latch
else:
  br label %latch
latch:
  %next = add nuw nsw i8 %i, 1
  %j.next = add i8 %j, 64
  %cont = icmp ult i8 %next, 8
  br i1 %cont, label %loop, label %exit
exit:
  ret void
}

; A split would execute the store twice at the boundary.
define void @header_effect(ptr %p) {
; CHECK-LABEL: @header_effect(
; CHECK:       store volatile i8 %i, ptr %p
; CHECK:       br i1 %cond, label %then, label %else
; CHECK-NOT:   store volatile
; CHECK:       ret void
entry:
  br label %loop
loop:
  %i = phi i8 [ 0, %entry ], [ %next, %latch ]
  store volatile i8 %i, ptr %p
  %done = icmp eq i8 %i, 8
  br i1 %done, label %exit, label %body
body:
  %cond = icmp ult i8 %i, 4
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %next = add nuw nsw i8 %i, 1
  br label %loop
exit:
  ret void
}

; %i starts at 1, so the first 149 iterations take the true branch.
; Reusing %unrelated for control would branch on poison after 127.
; The latch tests %i, but the final iteration must start with %next.
define void @unrelated_nsw() {
; CHECK-LABEL: @unrelated_nsw(
; CHECK:       [[IV:%.*]] = phi i8 [ 0, %entry.split ], [ [[INC:%.*]], %latch ]
; CHECK:       %unrelated = phi i8
; CHECK:       br i1 true,
; CHECK:       [[INC]] = add i8 [[IV]], 1
; CHECK-NEXT:  [[CMP:%.*]] = icmp ne i8 [[IV]], -108
; CHECK-NEXT:  br i1 [[CMP]], label %loop,
; CHECK:       %i.lcssa = phi i8 [ %next, %latch ]
; CHECK-NEXT:  br i1 true, label %loop.split.preheader, label %exit
; CHECK:       %i.split = phi i8 {{.*}}[ %i.lcssa,
; CHECK:       br i1 false,
; CHECK:       %cont.split = icmp ult i8 %i.split, -106
; CHECK-NEXT:  br i1 %cont.split, label %loop.split,
entry:
  br label %loop
loop:
  %unrelated = phi i8 [ 0, %entry ], [ %bad, %latch ]
  %i = phi i8 [ 1, %entry ], [ %next, %latch ]
  %cond = icmp ult i8 %i, 150
  br i1 %cond, label %then, label %else
then:
  call void @foo()
  br label %latch
else:
  br label %latch
latch:
  %bad = add nsw i8 %unrelated, 1
  %next = add nuw i8 %i, 1
  %cont = icmp ult i8 %i, 150
  br i1 %cont, label %loop, label %exit
exit:
  ret void
}

; With %s = 1, the nsw decrement of %right produces -1 (255 unsigned).
; The unsigned comparison remains true until %left reaches 208.
define i32 @two_ivs_latch(i8 %s) {
; CHECK-LABEL: @two_ivs_latch(
; CHECK:       br i1 %cond, label %then, label %else
; CHECK:       %cont = icmp ult i8 %left, %right
; CHECK-NEXT:  br i1 %cont, label %loop, label %exit
; CHECK-NOT:   br i1 false,
; CHECK:       ret i32
entry:
  br label %loop
loop:
  %left = phi i8 [ 0, %entry ], [ %ln, %latch ]
  %right = phi i8 [ %s, %entry ], [ %rn, %latch ]
  %cond = icmp ult i8 %left, 32
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %ln = add nuw i8 %left, 8
  %rn = add nsw i8 %right, -2
  %cont = icmp ult i8 %left, %right
  br i1 %cont, label %loop, label %exit
exit:
  %ret = zext i8 %left to i32
  ret i32 %ret
}

; The loop takes at most two backedges. Avoid expanding the dynamic
; exit count into a division when all three iterations take the true arm.
define i64 @dynamic_step_no_suffix(i64 noundef %s, i64 noundef %len, ptr %ptr) {
; CHECK-LABEL: @dynamic_step_no_suffix(
; CHECK-NOT:   udiv
; CHECK:       br i1 %cond, label %yes, label %no
; CHECK:       br i1 %cont, label %loop, label %exit
; CHECK-NOT:   br i1 false,
; CHECK:       ret i64 %iv
entry:
  %s0 = and i64 %s, 127
  %step = add nuw nsw i64 %s0, 1
  %n = and i64 %len, 3
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %latch ]
  %j = phi i64 [ 0, %entry ], [ %jn, %latch ]
  %cond = icmp ult i64 %j, 3
  br i1 %cond, label %yes, label %no
yes:
  store volatile i64 %iv, ptr %ptr, align 8
  br label %latch
no:
  store volatile i64 0, ptr %ptr, align 8
  br label %latch
latch:
  %jn = add nuw nsw i64 %j, 1
  %next = add nuw nsw i64 %iv, %step
  %cont = icmp ult i64 %next, %n
  br i1 %cont, label %loop, label %exit
exit:
  ret i64 %iv
}

; With step = 1 and n = 3, the third iteration takes the false arm.
define i64 @dynamic_step_with_suffix(i64 noundef %s, i64 noundef %len, ptr %ptr) {
; CHECK-LABEL: @dynamic_step_with_suffix(
; CHECK:       br i1 true, label %yes, label %no
; CHECK:       br i1 false, label %yes.split, label %no.split
entry:
  %s0 = and i64 %s, 127
  %step = add nuw nsw i64 %s0, 1
  %n = and i64 %len, 3
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %latch ]
  %j = phi i64 [ 0, %entry ], [ %jn, %latch ]
  %cond = icmp ult i64 %j, 2
  br i1 %cond, label %yes, label %no
yes:
  store volatile i64 %iv, ptr %ptr, align 8
  br label %latch
no:
  store volatile i64 0, ptr %ptr, align 8
  br label %latch
latch:
  %jn = add nuw nsw i64 %j, 1
  %next = add nuw nsw i64 %iv, %step
  %cont = icmp ult i64 %next, %n
  br i1 %cont, label %loop, label %exit
exit:
  ret i64 %iv
}

; If %choice is undef and n = 8, the first iteration always exits.
; Expanding s - umin(s, n) can use different values of s and enter the
; post-loop even though the pre-loop exit count is zero.
define i32 @undef_exit_start(i32 noundef %n, i1 %choice) {
; CHECK-LABEL: @undef_exit_start(
; CHECK-NOT:   @llvm.umin
; CHECK:       br i1 %cond, label %yes, label %no
; CHECK:       br i1 %cont, label %loop, label %exit
; CHECK:       ret i32
entry:
  %s = select i1 %choice, i32 5, i32 7
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %r = phi i32 [ %s, %entry ], [ %dec, %latch ]
  %cond = icmp ult i32 %i, 1
  br i1 %cond, label %yes, label %no
yes:
  br label %latch
no:
  br label %latch
latch:
  %next = add nuw i32 %i, 1
  %dec = add i32 %r, -1
  %cont = icmp ugt i32 %r, %n
  br i1 %cont, label %loop, label %exit
exit:
  ret i32 %i
}

; The exit count n + 1 can reuse %start, whose SCEV folds u - u to
; zero. Its two IR uses of u can differ. With n = 0, entering the post-loop
; is necessary even when %start happens to be zero.
define i32 @reused_exit_count(i1 noundef %arg, i1 %choice) {
; CHECK-LABEL: @reused_exit_count(
; CHECK:       %start = add i32 %n, %tmp
; CHECK-NEXT:  %in.range = icmp ult i32 %start, 4
; CHECK-NEXT:  call void @llvm.assume(i1 %in.range)
; CHECK-NEXT:  br label %loop
; CHECK:       br i1 %cond, label %yes, label %no
; CHECK:       br i1 %cont, label %loop, label %exit
; CHECK:       ret i32
entry:
  %n = zext i1 %arg to i32
  %u = select i1 %choice, i32 5, i32 6
  %d = sub i32 %u, %u
  %tmp = add i32 %d, 1
  %start = add i32 %n, %tmp
  ; Rule out poison so SCEV can reuse %start. All choices for %u keep
  ; %start in [0, 3], even when the two uses disagree.
  %in.range = icmp ult i32 %start, 4
  call void @llvm.assume(i1 %in.range)
  br label %loop
loop:
  %i = phi i32 [ %n, %entry ], [ %next, %latch ]
  %j = phi i32 [ %start, %entry ], [ %jn, %latch ]
  %cond = icmp ult i32 %j, 4
  br i1 %cond, label %yes, label %no
yes:
  br label %latch
no:
  br label %latch
latch:
  %next = add i32 %i, -1
  %jn = add nuw nsw i32 %j, 8
  %cont = icmp ne i32 %i, -1
  br i1 %cont, label %loop, label %exit
exit:
  ret i32 %i
}

; Neither a pointer comparison nor a comparison of two varying IVs
; provides a split point. The last condition holds throughout the loop
; even though its trip count is not constant.
define void @no_split_point(ptr %a, ptr %b, i32 %len) {
; CHECK-LABEL: @no_split_point(
; CHECK:       br i1 %ptrcmp, label %p, label %q
; CHECK:       br i1 %both, label %u, label %v
; CHECK:       br i1 %cond, label %yes, label %no
; CHECK:       br i1 %cont, label %loop, label %exit
entry:
  %n = or i32 %len, 1
  %end = add i32 %n, -1
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %j = phi i32 [ 1, %entry ], [ %jn, %latch ]
  %ptrcmp = icmp ult ptr %a, %b
  br i1 %ptrcmp, label %p, label %q
p:
  br label %mid
q:
  br label %mid
mid:
  %both = icmp ult i32 %i, %j
  br i1 %both, label %u, label %v
u:
  br label %last
v:
  br label %last
last:
  %cond = icmp ule i32 %i, %end
  br i1 %cond, label %yes, label %no
yes:
  br label %latch
no:
  br label %latch
latch:
  %jn = add i32 %j, 2
  %next = add nuw i32 %i, 1
  %cont = icmp ne i32 %next, %n
  br i1 %cont, label %loop, label %exit
exit:
  ret void
}

declare void @foo()
