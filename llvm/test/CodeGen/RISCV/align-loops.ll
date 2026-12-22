; RUN: llc < %s -mtriple=riscv64 | FileCheck %s

declare void @foo()

; Reference case: without llvm.loop.align metadata, RISCV emits no loop
; alignment.
define void @test_noalign(i32 %n, i32 %m) nounwind {
; CHECK-LABEL:    test_noalign:
; CHECK-NOT:        .p2align
; CHECK:            ret
entry:
  br label %outer

outer:
  %outer.iv = phi i32 [0, %entry], [%outer.iv.next, %outer_bb]
  br label %inner

inner:
  %inner.iv = phi i32 [0, %outer], [%inner.iv.next, %inner]
  call void @foo()
  %inner.iv.next = add i32 %inner.iv, 1
  %inner.cond = icmp ne i32 %inner.iv.next, %m
  br i1 %inner.cond, label %inner, label %outer_bb

outer_bb:
  %outer.iv.next = add i32 %outer.iv, 1
  %outer.cond = icmp ne i32 %outer.iv.next, %n
  br i1 %outer.cond, label %outer, label %exit

exit:
  ret void
}

; Each loop is aligned independently via its own llvm.loop.align metadata:
; the outer loop to 16 and the inner loop to 32.
define void @test_peralign(i32 %n, i32 %m) nounwind {
; CHECK-LABEL:    test_peralign:
; CHECK:            .p2align 4{{$}}
; CHECK-NEXT:     .LBB1_1: # %outer
; CHECK:            .p2align 5{{$}}
; CHECK-NEXT:     .LBB1_2: # %inner
entry:
  br label %outer

outer:
  %outer.iv = phi i32 [0, %entry], [%outer.iv.next, %outer_bb]
  br label %inner

inner:
  %inner.iv = phi i32 [0, %outer], [%inner.iv.next, %inner]
  call void @foo()
  %inner.iv.next = add i32 %inner.iv, 1
  %inner.cond = icmp ne i32 %inner.iv.next, %m
  br i1 %inner.cond, label %inner, label %outer_bb, !llvm.loop !2

outer_bb:
  %outer.iv.next = add i32 %outer.iv, 1
  %outer.cond = icmp ne i32 %outer.iv.next, %n
  br i1 %outer.cond, label %outer, label %exit, !llvm.loop !0

exit:
  ret void
}

; The "align-loops" attribute aligns every loop in the function. The inner loop
; is raised to 32 by its llvm.loop.align metadata.
define void @test_attr(i32 %n, i32 %m) nounwind "align-loops"="16" {
; CHECK-LABEL:    test_attr:
; CHECK:            .p2align 4{{$}}
; CHECK-NEXT:     .LBB2_1: # %outer
; CHECK:            .p2align 5{{$}}
; CHECK-NEXT:     .LBB2_2: # %inner
entry:
  br label %outer

outer:
  %outer.iv = phi i32 [0, %entry], [%outer.iv.next, %outer_bb]
  br label %inner

inner:
  %inner.iv = phi i32 [0, %outer], [%inner.iv.next, %inner]
  call void @foo()
  %inner.iv.next = add i32 %inner.iv, 1
  %inner.cond = icmp ne i32 %inner.iv.next, %m
  br i1 %inner.cond, label %inner, label %outer_bb, !llvm.loop !4

outer_bb:
  %outer.iv.next = add i32 %outer.iv, 1
  %outer.cond = icmp ne i32 %outer.iv.next, %n
  br i1 %outer.cond, label %outer, label %exit

exit:
  ret void
}

; The largest alignment the verifier accepts is clamped to the largest
; alignment the assembler accepts. No branch has to cross the padding.
define void @test_attr_max(i32 %n) nounwind "align-loops"="4294967296" {
; CHECK-LABEL:    test_attr_max:
; CHECK:            .p2align 31{{$}}
; CHECK-NEXT:     .LBB3_1: # %loop
; CHECK:            bnez {{.*}}, .LBB3_1
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  call void @foo()
  %iv.next = add i32 %iv, 1
  %cond = icmp ne i32 %iv.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  call void @foo()
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.align", i32 16}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.align", i32 32}
!4 = distinct !{!4, !3}
