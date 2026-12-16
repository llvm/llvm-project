; RUN: opt < %s -passes='loop-rotate<header-duplication;prepare-for-lto>' -pass-remarks-missed=loop-rotate -disable-output 2>&1 | count 0
; RUN: opt < %s -passes='loop-rotate<header-duplication;no-prepare-for-lto>' -pass-remarks-missed=loop-rotate -disable-output 2>&1 | FileCheck %s --implicit-check-not=remark
; RUN: opt < %s -passes='loop-rotate<no-header-duplication;no-prepare-for-lto>' -pass-remarks-missed=loop-rotate -disable-output 2>&1 | count 0

; No remark when raising -rotation-max-header-size cannot rotate the loop:
; - @big_call has a call that LTO may inline, and prepare-for-lto is set.
; - header duplication is off, so the limit is zero whatever the option says.
; - @minsize has a limit of zero from minsize, and the option does not change
;   it. Neither does @minsize_pragma's request for vectorization, which
;   rotates the loop.
; - @convergent calls a convergent function in its test, which is never copied.
; Without LTO, only @big_call is reported.

; CHECK: remark: <unknown>:0:0: loop not rotated: header too large (HeaderSize={{[0-9]+}}, Limit=16); -rotation-max-header-size={{[0-9]+}} would allow it
; CHECK-NOT: remark
; RUN: opt < %s -passes=loop-rotate -pass-remarks-missed=loop-rotate -disable-output 2>&1 | FileCheck %s --check-prefix=MIN --implicit-check-not=remark
; MIN: remark: <unknown>:0:0: loop not rotated: header too large (HeaderSize={{[0-9]+}}, Limit=16)

declare void @use(i32)
declare void @barrier(i32) convergent

define internal i32 @callee(i32 %x) {
  ret i32 %x
}

define void @big_call(i32 %end) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %c = call i32 @callee(i32 %i)
  %a1 = add i32 %c, 1
  %a2 = add i32 %a1, 2
  %a3 = add i32 %a2, 3
  %a4 = add i32 %a3, 4
  %a5 = add i32 %a4, 5
  %a6 = add i32 %a5, 6
  %a7 = add i32 %a6, 7
  %a8 = add i32 %a7, 8
  %a9 = add i32 %a8, 9
  %a10 = add i32 %a9, 10
  %a11 = add i32 %a10, 11
  %a12 = add i32 %a11, 12
  %a13 = add i32 %a12, 13
  %a14 = add i32 %a13, 14
  %a15 = add i32 %a14, 15
  %a16 = add i32 %a15, 16
  %cond = icmp eq i32 %a16, %end
  br i1 %cond, label %exit, label %loop.fin

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop

exit:
  ret void
}

define void @minsize(i32 %end) minsize {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %cond = icmp eq i32 %i, %end
  br i1 %cond, label %exit, label %loop.fin

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop

exit:
  ret void
}

define void @minsize_pragma(i32 %end) minsize {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %cond = icmp eq i32 %i, %end
  br i1 %cond, label %exit, label %loop.fin

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop, !llvm.loop !0

exit:
  ret void
}

define void @convergent(i32 %end) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  call void @barrier(i32 %i)
  %cond = icmp eq i32 %i, %end
  br i1 %cond, label %exit, label %loop.fin

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.vectorize.enable"}
