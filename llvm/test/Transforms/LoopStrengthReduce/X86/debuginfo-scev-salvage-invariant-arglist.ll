; RUN: opt -S -passes=loop-reduce < %s | FileCheck %s
; RUN: opt -S -passes=loop-reduce < %s | opt -S -strip-debug > %t.dbg.ll
; RUN: opt -S -strip-debug < %s | opt -S -passes=loop-reduce > %t.nodbg.ll
; RUN: diff %t.nodbg.ll %t.dbg.ll

; LSR must salvage debug records that use values defined outside the loop, but
; analyzing those values for the salvage must not change the code LSR emits.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; The debug record in %loop uses %inv, which is defined outside the loop, and
; %iv, which LSR replaces. Analyzing %inv must not make LSR reuse it when it
; expands %a + %b. LSR then erases %inv as well, so both locations are
; recovered from their SCEVs.

; CHECK-LABEL: define i64 @test(
; CHECK-NOT:     poison
; CHECK:         #dbg_value(!DIArgList(i32 %lsr.iv, i32 %a, i32 %b), ![[VAR:[0-9]+]], !DIExpression(DW_OP_LLVM_arg, 1, DW_OP_LLVM_arg, 2, DW_OP_plus, DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_LLVM_arg, 2, DW_OP_plus, DW_OP_minus, DW_OP_LLVM_arg, 1, DW_OP_div, DW_OP_LLVM_arg, 1, DW_OP_mul, DW_OP_plus, DW_OP_stack_value),
; CHECK-NOT:     poison
; CHECK:         ret i64 0

define i64 @test(i32 %a, i32 %b) {
entry:
  %inv = add i32 %a, %b
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = add i32 %inv, %iv
  %use = or i32 0, %sum
    #dbg_value(!DIArgList(i32 %inv, i32 %iv), !4, !DIExpression(DW_OP_LLVM_arg, 0, DW_OP_LLVM_arg, 1, DW_OP_plus, DW_OP_stack_value), !5)
  %iv.next = add i32 %iv, %a
  %cmp = icmp slt i32 %b, 0
  br i1 %cmp, label %loop, label %exit

exit:
  ret i64 0
}

; The debug record uses %inv, which is defined outside the loop and erased by
; LSR. Its SCEV is %a, so it is recovered as %a.

; CHECK-LABEL: define i64 @invariant_phi(
; CHECK-NOT:     poison
; CHECK:         #dbg_value(i32 %a, ![[VAR]], !DIExpression(),
; CHECK-NOT:     poison
; CHECK:         ret i64 0
; CHECK:       ![[VAR]] = !DILocalVariable(name: "x"

define i64 @invariant_phi(i32 %a, i32 %b, i1 %c) {
entry:
  br i1 %c, label %l, label %r

l:
  br label %pre

r:
  br label %pre

pre:
  %inv = phi i32 [ %a, %l ], [ %a, %r ]
  br label %loop

loop:
  %iv = phi i32 [ 0, %pre ], [ %iv.next, %loop ]
  %sum = add i32 %inv, %iv
  %use = or i32 0, %sum
    #dbg_value(i32 %inv, !4, !DIExpression(), !5)
  %iv.next = add i32 %iv, %b
  %cmp = icmp slt i32 %b, 0
  br i1 %cmp, label %loop, label %exit

exit:
  ret i64 0
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "test", scope: !1, file: !1, line: 1, type: !6, spFlags: DISPFlagDefinition, unit: !0)
!4 = !DILocalVariable(name: "x", scope: !3, file: !1, line: 2, type: !7)
!5 = !DILocation(line: 2, scope: !3)
!6 = !DISubroutineType(types: !{})
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
