; RUN: llc -mtriple=aarch64 < %s | FileCheck %s
; RUN: llc -mtriple=aarch64_be < %s | FileCheck %s

; The sdiv is expanded into scalar operations joined by a BUILD_VECTOR of
; v8i8, whose operands are i32. When the BUILD_VECTOR dies, each element is
; described by the low bits of its operand, which may be wider than it.
define i8 @wide_operands(<8 x i8> %v, <8 x i8> %w) !dbg !10 {
; CHECK-LABEL: wide_operands:
; CHECK:         sdiv w8, w9, w8
; CHECK-NEXT:  .Ltmp{{[0-9]+}}:
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 56 8] $w8
; CHECK:         sdiv w9, w10, w9
; CHECK-NEXT:  .Ltmp{{[0-9]+}}:
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 0 8] $w9
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 8 8] undef
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 16 8] undef
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 24 8] undef
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 32 8] undef
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 40 8] undef
; CHECK-NEXT:    //DEBUG_VALUE: wide_operands:r <- [DW_OP_LLVM_fragment 48 8] undef
; CHECK-NEXT:    add w0, w9, w8
  %r = sdiv <8 x i8> %v, %w, !dbg !12
    #dbg_value(<8 x i8> %r, !11, !DIExpression(), !12)
  %a = extractelement <8 x i8> %r, i32 0, !dbg !12
  %b = extractelement <8 x i8> %r, i32 7, !dbg !12
  %s = add i8 %a, %b, !dbg !12
  ret i8 %s, !dbg !12
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: true, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: !{})
!4 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed)
!5 = !DICompositeType(tag: DW_TAG_array_type, baseType: !4, size: 64, flags: DIFlagVector, elements: !{!6})
!6 = !DISubrange(count: 8)
!10 = distinct !DISubprogram(name: "wide_operands", type: !3, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocalVariable(name: "r", scope: !10, type: !5)
!12 = !DILocation(line: 1, scope: !10)
