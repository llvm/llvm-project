; RUN: llc -mtriple=thumbv7em-none-eabi -mcpu=cortex-m7 -O3 < %s | FileCheck %s

; The "align-loops" function attribute replaces the preferred loop alignment (8
; on cortex-m7), both for loops and for the blocks following a block that does
; not fall through, which ARMConstantIslands aligns at -O3.

declare void @foo()
declare void @bar()

; CHECK-LABEL: default:
; CHECK:         .p2align 3
; CHECK-NEXT:  .LBB0_1: @ %loop
; CHECK:         .p2align 3
; CHECK-NEXT:  .LBB0_4: @ %else
define void @default(i32 %n, i1 %c) nounwind {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  br i1 %c, label %then, label %else

then:
  call void @foo()
  call void @foo()
  ret void

else:
  call void @bar()
  call void @bar()
  ret void
}

; CHECK-LABEL: align1:
; CHECK-NOT:     .p2align
; CHECK:       .Lfunc_end1:
define void @align1(i32 %n, i1 %c) nounwind "align-loops"="1" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  br i1 %c, label %then, label %else

then:
  call void @foo()
  call void @foo()
  ret void

else:
  call void @bar()
  call void @bar()
  ret void
}

; CHECK-LABEL: align32:
; CHECK:         .p2align 5
; CHECK-NEXT:  .LBB2_1: @ %loop
; CHECK:         .p2align 5
; CHECK-NEXT:  .LBB2_4: @ %else
define void @align32(i32 %n, i1 %c) nounwind "align-loops"="32" {
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  br i1 %c, label %then, label %else

then:
  call void @foo()
  call void @foo()
  ret void

else:
  call void @bar()
  call void @bar()
  ret void
}

; The largest alignment the verifier accepts is clamped to the largest
; alignment the assembler accepts. No branch has to cross the padding.
; CHECK-LABEL: align_max:
; CHECK:         .p2align 31{{$}}
; CHECK-NEXT:  .LBB3_1: @ %loop
; CHECK:         bne .LBB3_1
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
  call void @bar()
  ret void
}
