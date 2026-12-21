; RUN: opt -passes=loop-bound-split -verify-each -S < %s | FileCheck %s
; RUN: opt -passes=forceattrs,loop-bound-split -force-attribute=may_exit:willreturn \
; RUN:   -force-attribute=may_exit:nounwind -verify-each -S < %s | FileCheck %s --check-prefix=RETURNS

; The internal condition need not execute when n is zero.
define void @zero_trip(i32 %n, i32 %u) {
; CHECK-LABEL: @zero_trip(
; CHECK:       br i1 %cont, label %body, label %exit
; CHECK:       br i1 %cond, label %yes, label %no
entry:
  %bound = or i32 %u, 1
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %cont = icmp ult i32 %i, %n
  br i1 %cont, label %body, label %exit
body:
  %cond = icmp ult i32 %i, %bound
  br i1 %cond, label %yes, label %no
yes:
  br label %latch
no:
  br label %latch
latch:
  %next = add nuw i32 %i, 1
  br label %loop
exit:
  ret void
}

; The comparison can be poison without causing UB if the call does not
; return. Moving the branch condition into the header would consume it.
define void @implicit_exit(i32 %u) {
; CHECK-LABEL: @implicit_exit(
; CHECK:       br i1 %cont, label %body, label %exit
; CHECK:       call void @may_exit()
; CHECK-NEXT:  br i1 %cond, label %then, label %else
;
; With nounwind and willreturn the branch must execute.
; RETURNS-LABEL: @implicit_exit(
; RETURNS:       [[END:%.*]] = sub i32 10, %start
; RETURNS:       [[CONT:%.*]] = icmp ne i32 %i, [[END]]
; RETURNS-NEXT:  br i1 [[CONT]], label %body,
; RETURNS:       call void @may_exit()
; RETURNS-NEXT:  br i1 true, label %then, label %else
; RETURNS:       br i1 false, label %then.split, label %else.split
entry:
  %start = and i32 %u, 7
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %j = phi i32 [ %start, %entry ], [ %j.next, %latch ]
  %cont = icmp ult i32 %i, 20
  br i1 %cont, label %body, label %exit
body:
  %cond = icmp ult i32 %j, 10
  call void @may_exit()
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %i.next = add nuw nsw i32 %i, 1
  %j.next = add nuw nsw i32 %j, 1
  br label %loop
exit:
  ret void
}

; The two-entry cycle may run forever without reaching the branch in
; %merge, even though %merge dominates the latch.
define void @irreducible(i32 %u, i1 %choose, i1 %spin) {
; CHECK-LABEL: @irreducible(
; CHECK:       br i1 %cont, label %body, label %exit
; CHECK:       br i1 %cond, label %then, label %else
entry:
  %start = and i32 %u, 7
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %j = phi i32 [ %start, %entry ], [ %j.next, %latch ]
  %cont = icmp ult i32 %i, 20
  br i1 %cont, label %body, label %exit
body:
  br i1 %choose, label %a, label %b
a:
  br i1 %spin, label %b, label %merge
b:
  br i1 %spin, label %a, label %merge
merge:
  %cond = icmp ult i32 %j, 10
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %i.next = add nuw nsw i32 %i, 1
  %j.next = add nuw nsw i32 %j, 1
  br label %loop
exit:
  ret void
}

; @may_exit_at can return for i = 0 and exit for i = 1. The only
; executed comparison then has a defined result even if %u is undef.
; The new latch test must not branch on the unfrozen value of %k - 1.
define void @undef_latch(i1 %u) {
; CHECK-LABEL: @undef_latch(
; CHECK:       [[LAST:%.*]] = add nsw i32 %k, -1
; CHECK:       [[END:%.*]] = freeze i32 [[LAST]]
; CHECK:       [[CONT:%.*]] = icmp ne i32 %i, [[END]]
; CHECK-NEXT:  br i1 [[CONT]], label %loop,
; CHECK:       icmp ne i32 [[END]], 7
entry:
  %k = select i1 %u, i32 1, i32 2
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %r = phi i32 [ 8, %entry ], [ %dec, %latch ]
  call void @may_exit_at(i32 %i)
  %cond = icmp ult i32 %i, %k
  br i1 %cond, label %yes, label %no
yes:
  br label %latch
no:
  br label %latch
latch:
  %next = add nuw nsw i32 %i, 1
  %dec = add nsw i32 %r, -1
  %cont = icmp ne i32 %dec, 0
  br i1 %cont, label %loop, label %exit
exit:
  ret void
}

; The new header test observes %k before the call for i = 1. The assume
; rules out poison but still allows %k to be either 1 or 2 on each use.
define void @undef_header(i1 %choice) {
; CHECK-LABEL: @undef_header(
; CHECK:       [[END:%.*]] = freeze i32 %k
; CHECK:       [[CONT:%.*]] = icmp ne i32 %i, [[END]]
; CHECK-NEXT:  br i1 [[CONT]], label %body,
; CHECK:       icmp ne i32 [[END]], 8
entry:
  %k = select i1 %choice, i32 1, i32 2
  %in.range = icmp ult i32 %k, 3
  call void @llvm.assume(i1 %in.range)
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %r = phi i32 [ 8, %entry ], [ %dec, %latch ]
  %cont = icmp ne i32 %r, 0
  br i1 %cont, label %body, label %exit
body:
  call void @may_exit_at(i32 %i)
  %cond = icmp ult i32 %i, %k
  br i1 %cond, label %yes, label %no
yes:
  br label %latch
no:
  br label %latch
latch:
  %next = add nuw nsw i32 %i, 1
  %dec = add nsw i32 %r, -1
  br label %loop
exit:
  ret void
}

declare void @may_exit_at(i32)
declare void @may_exit()
