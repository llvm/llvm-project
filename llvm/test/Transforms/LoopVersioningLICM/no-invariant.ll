; REQUIRES: asserts
; RUN: opt -passes='function(loop-versioning-licm)' -disable-output \
; RUN:     -debug-only=loop-versioning-licm,loop-accesses < %s 2>&1 | FileCheck %s

; Loop access analysis is expensive, so it must not run on a loop without an
; access to an invariant address.

; CHECK-NOT: LAA: Checking a loop
; CHECK: Invariant not found
define void @no_invariant(ptr %a, ptr %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds i32, ptr %a, i64 %i
  %q = getelementptr inbounds i32, ptr %b, i64 %i
  %v = load i32, ptr %q
  store i32 %v, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; CHECK: LAA: Checking a loop in 'no_runtime_check'
; CHECK: LAA: Runtime check not found
define void @no_runtime_check(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds i32, ptr %a, i64 %i
  %v = load i32, ptr %b
  store i32 %v, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}
