; RUN: llc -O2 -stop-after=loop-reduce < %s | FileCheck %s --check-prefixes=CHECK,DBG
; RUN: opt -strip-debug < %s | llc -O2 -stop-after=loop-reduce | FileCheck %s

;; Salvaging in %loop3 must not change %loop2. See #228421.

target triple = "x86_64-unknown-linux-gnu"

define void @test(i1 %c, ptr %p) !dbg !3 {
; CHECK-LABEL: define void @test(
; CHECK-NOT:     %c.i64
; CHECK:       loop2.preheader:
; CHECK-NEXT:    [[EXT:%.*]] = zext i1 %c to i64
; CHECK-NEXT:    shl nuw nsw i64 [[EXT]], 3
; CHECK:       loop3:
; CHECK-NEXT:    %iv3 = phi i64
; CHECK-NEXT:    store volatile i64 %iv3, ptr %p
; DBG-NEXT:      #dbg_value(i64 %iv3, {{.*}}, !DIExpression(DW_OP_consts, 2, DW_OP_mul, DW_OP_stack_value),
; CHECK-NEXT:    %iv3.next = add i64 %iv3, 1
; CHECK-NEXT:    br label %loop3
entry:
  %c.i64 = zext i1 %c to i64
  br label %loop1

loop1:
  %iv1 = phi i64 [ %c.i64, %entry ], [ 0, %loop1 ]
  br i1 %c, label %loop1, label %loop2.preheader

loop2.preheader:
  %c.i16 = zext i1 %c to i16
  %c.i32 = zext i1 %c to i32
  br label %loop2

loop2:
  %idx = phi i32 [ %c.i32, %loop2.preheader ], [ %idx.next, %loop2 ]
  %iv2 = phi i16 [ %c.i16, %loop2.preheader ], [ %iv2.next, %loop2 ]
  %idx.ext = sext i32 %idx to i64
  %gep = getelementptr [8 x i8], ptr %p, i64 %idx.ext
  store i64 0, ptr %gep, align 8
  %iv2.next = add i16 %iv2, 1
  %idx.next = zext i16 %iv2.next to i32
  br i1 false, label %loop2, label %loop3

loop3:
  %iv3 = phi i64 [ 0, %loop2 ], [ %iv3.next, %loop3 ]
  %dbg.iv = phi i64 [ 0, %loop2 ], [ %dbg.iv.next, %loop3 ]
  store volatile i64 %iv3, ptr %p, align 8
    #dbg_value(i64 %dbg.iv, !5, !DIExpression(), !6)
  %iv3.next = add i64 %iv3, 1
  %dbg.iv.next = add i64 %dbg.iv, 2
  br label %loop3
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "test", scope: !1, file: !1, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!4 = !DISubroutineType(types: !{})
!5 = !DILocalVariable(name: "i", scope: !3, file: !1)
!6 = !DILocation(line: 0, scope: !3)
