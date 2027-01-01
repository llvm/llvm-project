; RUN: llc -mtriple=x86_64-unknown-linux-gnu < %s | FileCheck %s

; DAGCombiner::visitADDLike folds
;   add(mul(add(A, CA), CM), CB) -> add(mul(A, CM), CM*CA+CB)
; and its "intermediate add" variant into a new MUL node. That node used to get
; its debug location from CB. CB is a ConstantSDNode, which is usually shared
; with other users (here CM == CB is literally the same node) and therefore has
; no meaningful source location of its own, so the multiply ended up without a
; location. It must inherit the location of the MUL node it replaces.
;
; The checks of these two functions are written by hand: the .loc directives of
; this IR are emitted before .cfi_startproc, which the x86 matcher of
; update_llc_test_checks.py does not accept.

define i64 @case1(i64 %a) !dbg !10 {
; CHECK-LABEL: case1:
; CHECK:       # %bb.0:
; CHECK-NEXT:    leaq (%rdi,%rdi,2), %rax
; CHECK-NEXT:    shlq $4, %rax
; CHECK-NEXT:  .Ltmp0:
; CHECK-NEXT:    .loc 0 8 3 prologue_end
; CHECK-NEXT:    addq $2352, %rax
; CHECK-NEXT:    .loc 0 9 3
; CHECK-NEXT:    retq
  %inner = add i64 %a, 48, !dbg !20
  %mul   = mul i64 %inner, 48, !dbg !21
  %root  = add i64 %mul, 48, !dbg !23
  ret i64 %root, !dbg !24
}

; The multiply of case2 must be attributed to the "mul" line (14).

define i64 @case2(i64 %a, i64 %b) !dbg !11 {
; CHECK-LABEL: case2:
; CHECK:       # %bb.0:
; CHECK-NEXT:    leaq (%rdi,%rdi,2), %rax
; CHECK-NEXT:    shlq $4, %rax
; CHECK-NEXT:  .Ltmp2:
; CHECK-NEXT:    .loc 0 16 3 prologue_end
; CHECK-NEXT:    leaq 2352(%rax,%rsi), %rax
; CHECK-NEXT:    .loc 0 17 3
; CHECK-NEXT:    retq
  %inner = add i64 %a, 48, !dbg !30
  %mul   = mul i64 %inner, 48, !dbg !31
  %mid   = add i64 %mul, %b, !dbg !32
  %root  = add i64 %mid, 48, !dbg !33
  ret i64 %root, !dbg !34
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "add-mul-debugloc.c", directory: "/")
!3 = !{i32 2, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !6)
!6 = !{null}
!10 = distinct !DISubprogram(name: "case1", scope: !1, file: !1, line: 5, type: !5,
                             scopeLine: 5, spFlags: DISPFlagDefinition, unit: !0)
!11 = distinct !DISubprogram(name: "case2", scope: !1, file: !1, line: 12, type: !5,
                             scopeLine: 12, spFlags: DISPFlagDefinition, unit: !0)
!20 = !DILocation(line: 6, column: 3, scope: !10)
!21 = !DILocation(line: 7, column: 3, scope: !10)
!23 = !DILocation(line: 8, column: 3, scope: !10)
!24 = !DILocation(line: 9, column: 3, scope: !10)
!30 = !DILocation(line: 13, column: 3, scope: !11)
!31 = !DILocation(line: 14, column: 3, scope: !11)
!32 = !DILocation(line: 15, column: 3, scope: !11)
!33 = !DILocation(line: 16, column: 3, scope: !11)
!34 = !DILocation(line: 17, column: 3, scope: !11)
