; Test that the last-call-to-static bonus is not granted to a call site that
; sits inside a "dispatch switch": a switch whose cases mostly tail-call a
; distinct callee. Inlining each such callee relocates its body into the
; caller's switch without a net code-size win and bloats the hot dispatch
; region, so the handlers below must NOT be inlined.
;
; A plain sole tail call that is not in a switch must still get the bonus and
; be inlined (see @plain_caller below).
;
; The loop-unroll preprocessing makes the callee bodies big enough that they
; only become inline candidates through the large LastCallToStaticBonus, the
; same recipe used by last-call-bonus.ll.

; RUN: opt < %s -passes='function(require<opt-remark-emit>,loop-unroll),require<profile-summary>,cgscc(inline)' -unroll-threshold=15000 -inline-threshold=250 -S | FileCheck %s

declare void @extern()

define internal i32 @h0(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h1(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h2(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h3(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h4(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h5(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h6(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

define internal i32 @h7(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

; Dispatch switch: 8 cases, each tail-calls a distinct handler. The handlers
; must not be inlined into @dispatcher.
define i32 @dispatcher(i32 %t, ptr %p) {
entry:
  switch i32 %t, label %default [
    i32 0, label %c0
    i32 1, label %c1
    i32 2, label %c2
    i32 3, label %c3
    i32 4, label %c4
    i32 5, label %c5
    i32 6, label %c6
    i32 7, label %c7
  ]
c0:
  %r0 = call i32 @h0(ptr %p)
  ret i32 %r0
c1:
  %r1 = call i32 @h1(ptr %p)
  ret i32 %r1
c2:
  %r2 = call i32 @h2(ptr %p)
  ret i32 %r2
c3:
  %r3 = call i32 @h3(ptr %p)
  ret i32 %r3
c4:
  %r4 = call i32 @h4(ptr %p)
  ret i32 %r4
c5:
  %r5 = call i32 @h5(ptr %p)
  ret i32 %r5
c6:
  %r6 = call i32 @h6(ptr %p)
  ret i32 %r6
c7:
  %r7 = call i32 @h7(ptr %p)
  ret i32 %r7
default:
  ret i32 -1
}

; CHECK-LABEL: define i32 @dispatcher
; CHECK: call i32 @h0
; CHECK: call i32 @h1
; CHECK: call i32 @h2
; CHECK: call i32 @h3
; CHECK: call i32 @h4
; CHECK: call i32 @h5
; CHECK: call i32 @h6
; CHECK: call i32 @h7

; A big sole-call function used by the positive control below.
define internal i32 @tail_wrapper(ptr %p) {
entry:
  br label %bb1
bb1:
  %ind = phi i32 [ 0, %entry ], [ %inc, %bb1 ]
  call void @extern()
  %inc = add nsw i32 %ind, 1
  %cmp = icmp sgt i32 %inc, 100
  br i1 %cmp, label %ret, label %bb1
ret:
  ret i32 0
}

; Positive control: a sole tail call that is NOT in a switch keeps the bonus
; and must be inlined.
define i32 @plain_caller(ptr %p) {
entry:
  %r = call i32 @tail_wrapper(ptr %p)
  ret i32 %r
}

; CHECK-LABEL: define i32 @plain_caller
; CHECK-NOT: call i32 @tail_wrapper
