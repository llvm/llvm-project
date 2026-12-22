; RUN: llc -mtriple=x86_64 < %s | FileCheck %s

; The "align-loops" function attribute replaces the target's preferred loop
; alignment (16 on x86). The loop is aligned to the larger of the attribute and
; llvm.loop.align metadata.

declare void @foo()

; CHECK-LABEL: default:
; CHECK:         .p2align 4{{$}}
; CHECK-NEXT:  .LBB0_1: # %loop
define void @default(i32 %n) nounwind {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: align64:
; CHECK:         .p2align 6{{$}}
; CHECK-NEXT:  .LBB1_1: # %loop
define void @align64(i32 %n) nounwind "align-loops"="64" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: align8:
; CHECK:         .p2align 3{{$}}
; CHECK-NEXT:  .LBB2_1: # %loop
define void @align8(i32 %n) nounwind "align-loops"="8" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: align1:
; CHECK-NOT:     .p2align
; CHECK:         retq
define void @align1(i32 %n) nounwind "align-loops"="1" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: align8_metadata32:
; CHECK:         .p2align 5{{$}}
; CHECK-NEXT:  .LBB4_1: # %loop
define void @align8_metadata32(i32 %n) nounwind "align-loops"="8" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit, !llvm.loop !0

exit:
  ret void
}

; CHECK-LABEL: align64_metadata16:
; CHECK:         .p2align 6{{$}}
; CHECK-NEXT:  .LBB5_1: # %loop
define void @align64_metadata16(i32 %n) nounwind "align-loops"="64" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit, !llvm.loop !2

exit:
  ret void
}

; CHECK-LABEL: align1_metadata16:
; CHECK:         .p2align 4{{$}}
; CHECK-NEXT:  .LBB6_1: # %loop
define void @align1_metadata16(i32 %n) nounwind "align-loops"="1" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit, !llvm.loop !4

exit:
  ret void
}

; The value is parsed as base 10, so a leading zero is not an octal prefix.
; CHECK-LABEL: align016:
; CHECK:         .p2align 4{{$}}
; CHECK-NEXT:  .LBB7_1: # %loop
define void @align016(i32 %n) nounwind "align-loops"="016" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; CHECK-LABEL: align08:
; CHECK:         .p2align 3{{$}}
; CHECK-NEXT:  .LBB8_1: # %loop
define void @align08(i32 %n) nounwind "align-loops"="08" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; The largest alignment the verifier accepts is clamped to the largest
; alignment the assembler accepts.
; CHECK-LABEL: align_max:
; CHECK:         .p2align 31{{$}}
; CHECK-NEXT:  .LBB9_1: # %loop
define void @align_max(i32 %n) nounwind "align-loops"="4294967296" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.align", i32 32}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.align", i32 16}
!4 = distinct !{!4, !3}
