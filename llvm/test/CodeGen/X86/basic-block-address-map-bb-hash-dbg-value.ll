; RUN: llc < %s -mtriple=x86_64 -basic-block-address-map -emit-bb-hash | FileCheck %s

; The block hashes must not depend on debug instructions: @with_dbg is
; @without_dbg plus debug values in the entry block.

; CHECK-LABEL: .section .llvm_bb_addr_map,"o",@llvm_bb_addr_map,.text.without_dbg
; CHECK:       .quad [[H0:-?[0-9]+]]
; CHECK:       .quad [[H1:-?[0-9]+]]
; CHECK:       .quad [[H2:-?[0-9]+]]
; CHECK-LABEL: .section .llvm_bb_addr_map,"o",@llvm_bb_addr_map,.text.with_dbg
; CHECK:       .quad [[H0]]
; CHECK:       .quad [[H1]]
; CHECK:       .quad [[H2]]

declare i32 @g(i32)

define i32 @without_dbg(i32 %a, i32 %b) section ".text.without_dbg" {
entry:
  %x = mul i32 %a, 3
  %w = call i32 @g(i32 %x)
  %c = icmp sgt i32 %w, %b
  br i1 %c, label %then, label %exit

then:
  %s = call i32 @g(i32 %w)
  br label %exit

exit:
  %r = phi i32 [ %s, %then ], [ 0, %entry ]
  ret i32 %r
}

define i32 @with_dbg(i32 %a, i32 %b) section ".text.with_dbg" !dbg !4 {
entry:
  %x = mul i32 %a, 3
    #dbg_value(i32 %x, !6, !DIExpression(), !7)
  %w = call i32 @g(i32 %x)
    #dbg_value(i32 %w, !6, !DIExpression(), !7)
  %c = icmp sgt i32 %w, %b
  br i1 %c, label %then, label %exit

then:
  %s = call i32 @g(i32 %w)
  br label %exit

exit:
  %r = phi i32 [ %s, %then ], [ 0, %entry ]
  ret i32 %r
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: !{})
!4 = distinct !DISubprogram(name: "with_dbg", scope: !1, file: !1, line: 1, type: !3, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!6 = !DILocalVariable(name: "x", scope: !4, file: !1, line: 1, type: !5)
!7 = !DILocation(line: 1, scope: !4)
