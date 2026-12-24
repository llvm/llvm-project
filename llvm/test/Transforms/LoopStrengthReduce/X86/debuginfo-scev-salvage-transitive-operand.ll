; RUN: opt -S -passes=loop-reduce < %s | opt -S -strip-debug > %t.dbg.ll
; RUN: opt -S -strip-debug < %s | opt -S -passes=loop-reduce > %t.nodbg.ll
; RUN: diff %t.nodbg.ll %t.dbg.ll

; Analyzing the location of a debug record for its salvage must not change
; the code LSR emits.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; The location %t is defined in the loop, but its SCEV is built from %inv,
; which is defined outside of it. Without the debug record, ScalarEvolution
; never analyzes %inv on its own, so LSR must not reuse it to expand %a + %b.
define i64 @transitive(i32 %a, i32 %b) {
entry:
  %inv = add i32 %a, %b
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = add i32 %inv, %iv
  %use = or i32 0, %sum
  %t = mul i32 %inv, 3
    #dbg_value(i32 %t, !4, !DIExpression(), !5)
  %iv.next = add i32 %iv, %a
  %cmp = icmp slt i32 %b, 0
  br i1 %cmp, label %loop, label %exit

exit:
  ret i64 0
}

; %inv is analyzed for %mul whether or not the debug record is present, and
; LSR may reuse it in both cases. The debug record must not drop that.
define i64 @preexisting(i32 %a, i32 %b, ptr %p) {
entry:
  %inv = add i32 %a, %b
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = add i32 %inv, %iv
  %use = or i32 0, %sum
  %mul = mul i32 %inv, %iv
  store i32 %mul, ptr %p
    #dbg_value(i32 %inv, !4, !DIExpression(), !5)
  %iv.next = add i32 %iv, %a
  %cmp = icmp slt i32 %b, 0
  br i1 %cmp, label %loop, label %exit

exit:
  ret i64 0
}

; As above, but %inv is only reached as an operand of the location %t. The
; mapping of %inv, which exists before the analysis of %t, must be kept.
define i64 @preexisting_operand(i32 %a, i32 %b, ptr %p) {
entry:
  %inv = add i32 %a, %b
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = add i32 %inv, %iv
  %use = or i32 0, %sum
  %mul = mul i32 %inv, %iv
  store i32 %mul, ptr %p
  %t = mul i32 %inv, 3
    #dbg_value(i32 %t, !4, !DIExpression(), !5)
  %iv.next = add i32 %iv, %a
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
