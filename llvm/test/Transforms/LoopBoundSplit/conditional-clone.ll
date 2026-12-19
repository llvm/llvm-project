; RUN: opt -passes=loop-bound-split -verify-each -S < %s | FileCheck %s

; gc.result must refer to the last statepoint, even if the post-loop runs.
; A token cannot be merged in an exit PHI.
define i32 @token_live_out() gc "statepoint-example" {
; CHECK-LABEL: @token_live_out(
; CHECK:       br i1 %cond, label %then, label %else
; CHECK:       %tok = call token
; CHECK-NOT:   call token
; CHECK:       %r = call i32 @llvm.experimental.gc.result.i32(token %tok)
; CHECK-NEXT:  ret i32 %r
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %cond = icmp ult i32 %i, 4
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %tok = call token (i64, i32, ptr, i32, i32, ...) @llvm.experimental.gc.statepoint.p0(
      i64 1, i32 0, ptr elementtype(i32 (i32)) @id, i32 1, i32 0, i32 %i, i32 0, i32 0)
  %next = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %next, 8
  br i1 %cont, label %loop, label %exit
exit:
  %r = call i32 @llvm.experimental.gc.result.i32(token %tok)
  ret i32 %r
}

; If only the integer result escapes, each copy uses its own token.
define i32 @token_local() gc "statepoint-example" {
; CHECK-LABEL: @token_local(
; CHECK:       br i1 true,
; CHECK:       %tok = call token
; CHECK-NEXT:  %r = call i32 @llvm.experimental.gc.result.i32(token %tok)
; CHECK:       br i1 false,
; CHECK:       %tok.split = call token
; CHECK-NEXT:  %r.split = call i32 @llvm.experimental.gc.result.i32(token %tok.split)
; CHECK:       phi i32 [ %r.split, %latch.split ]
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %cond = icmp ult i32 %i, 4
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %tok = call token (i64, i32, ptr, i32, i32, ...) @llvm.experimental.gc.statepoint.p0(
      i64 1, i32 0, ptr elementtype(i32 (i32)) @id, i32 1, i32 0, i32 %i, i32 0, i32 0)
  %r = call i32 @llvm.experimental.gc.result.i32(token %tok)
  %next = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %next, 8
  br i1 %cont, label %loop, label %exit
exit:
  ret i32 %r
}

; Splitting would introduce a control dependence on the split point.
define void @convergent_call(i32 %k) {
; CHECK-LABEL: @convergent_call(
; CHECK:       call void @conv()
; CHECK:       br i1 %cond, label %then, label %else
; CHECK-NOT:   call void @conv()
; CHECK:       ret void
entry:
  %bound = call i32 @llvm.umax.i32(i32 %k, i32 1)
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  call void @conv() convergent
  %cond = icmp ult i32 %i, %bound
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %next = add nuw nsw i32 %i, 1
  %cont = icmp ult i32 %next, 8
  br i1 %cont, label %loop, label %exit
exit:
  ret void
}

; An indirect branch prevents creation of a loop preheader.
define void @indirect_entry(ptr %target, i1 %c) {
; CHECK-LABEL: @indirect_entry(
; CHECK:       indirectbr ptr %target, [label %loop, label %exit]
; CHECK:       br i1 %c, label %loop,
entry:
  indirectbr ptr %target, [label %loop, label %exit]
loop:
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

; The outer loop contains a subloop. The inner exit is not an icmp.
define void @nested(i1 %more, i1 %again) {
; CHECK-LABEL: @nested(
; CHECK:       br i1 %more, label %inner, label %latch
; CHECK:       br i1 %again, label %outer, label %exit
entry:
  br label %outer
outer:
  br label %inner
inner:
  br i1 %more, label %inner, label %latch
latch:
  br i1 %again, label %outer, label %exit
exit:
  ret void
}

; A single exit block can have two exiting predecessors.
define void @multiple_exiting_blocks(i1 %stop) {
; CHECK-LABEL: @multiple_exiting_blocks(
; CHECK:       br i1 %stop, label %exit, label %body
; CHECK:       br i1 %cond, label %then, label %else
; CHECK:       br i1 %cont, label %loop, label %exit
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  br i1 %stop, label %exit, label %body
body:
  %cond = icmp ult i32 %i, 4
  br i1 %cond, label %then, label %else
then:
  br label %latch
else:
  br label %latch
latch:
  %next = add nuw i32 %i, 1
  %cont = icmp ult i32 %next, 8
  br i1 %cont, label %loop, label %exit
exit:
  ret void
}

declare i32 @id(i32)
declare void @conv() convergent
