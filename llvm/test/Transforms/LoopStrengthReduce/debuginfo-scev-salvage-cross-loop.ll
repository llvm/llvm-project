; RUN: opt -S -passes=loop-reduce -verify-each %s | FileCheck %s
; REQUIRES: x86-registered-target

; LSR folds %j's loop-exit use to 14 and deletes the recurrence. Its debug
; value is twice the first loop's iteration count. The second loop is
; considered first, so use %i only after rejecting the second loop's IV.

target triple = "x86_64-unknown-linux-gnu"

declare void @observe(i64)

define void @two_loops(i64 %n) !dbg !4 {
; CHECK-LABEL: define void @two_loops(
entry:
  br label %first

first:
; CHECK:      first:
; CHECK-NEXT:   %i = phi i64
; CHECK-NEXT:   #dbg_value(i64 %i, ![[J:[0-9]+]], !DIExpression(DW_OP_consts, 2, DW_OP_mul, DW_OP_stack_value),
  %i = phi i64 [ 0, %entry ], [ %i.next, %first ]
  %j = phi i64 [ 0, %entry ], [ %j.next, %first ]
  #dbg_value(i64 %j, !6, !DIExpression(), !8)
  call void @observe(i64 %i)
  %j.next = add nuw nsw i64 %j, 2
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ult i64 %i.next, 8
  br i1 %more, label %first, label %between

between:
; CHECK:      between:
; CHECK-NEXT:   call void @observe(i64 14)
  %result = phi i64 [ %j, %first ]
  call void @observe(i64 %result)
  br label %second

second:
  %a = phi i64 [ 0, %between ], [ %a.next, %second ]
  call void @observe(i64 %a)
  %a.next = add nuw nsw i64 %a, 1
  %a.more = icmp slt i64 %a.next, %n
  br i1 %a.more, label %second, label %exit

exit:
  ret void
}

; CHECK: ![[J]] = !DILocalVariable(name: "j",

!llvm.module.flags = !{!0}
!llvm.dbg.cu = !{!1}
!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !DICompileUnit(language: DW_LANG_C, file: !2, producer: "llvm", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!2 = !DIFile(filename: "two-loops.c", directory: "/")
!4 = distinct !DISubprogram(name: "two_loops", scope: !2, file: !2, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !1)
!5 = !DISubroutineType(types: !{})
!6 = !DILocalVariable(name: "j", scope: !4, file: !2, line: 2, type: !7)
!7 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!8 = !DILocation(line: 2, column: 1, scope: !4)
