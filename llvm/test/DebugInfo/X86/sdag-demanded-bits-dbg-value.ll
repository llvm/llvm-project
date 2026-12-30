; RUN: llc -mtriple=x86_64 < %s | FileCheck %s

; Simplifying a value by its demanded bits or elements only preserves those
; bits or elements, so its debug values no longer describe it.

; Only the low 16 bits of %r are used, so the add is replaced by %v.
define i32 @replaced(i32 %v) !dbg !10 {
; CHECK-LABEL: replaced:
; CHECK:         #DEBUG_VALUE: replaced:r <- undef
; CHECK-NOT:     #DEBUG_VALUE: replaced:r
; CHECK:         movzwl %di, %eax
  %r = add i32 %v, 65536, !dbg !12
    #dbg_value(i32 %r, !11, !DIExpression(), !12)
  %m = and i32 %r, 65535, !dbg !12
  ret i32 %m, !dbg !12
}

; Only the low 16 bits of %r are used, so the sext of the trunc feeding it is
; dropped, which changes the high bits of %r in place.
define i32 @in_place(i32 %a) !dbg !20 {
; CHECK-LABEL: in_place:
; CHECK:         addl $8, %edi
; CHECK:         #DEBUG_VALUE: in_place:r <- undef
; CHECK-NOT:     #DEBUG_VALUE: in_place:r
; CHECK:         movzwl %di, %eax
  %t = trunc i32 %a to i16, !dbg !22
  %s = sext i16 %t to i32, !dbg !22
  %r = add i32 %s, 8, !dbg !22
    #dbg_value(i32 %r, !21, !DIExpression(), !22)
  %m = and i32 %r, 65535, !dbg !22
  ret i32 %m, !dbg !22
}

; Only lane 0 of %r is used, so the other lanes of the constant are dropped.
define void @lane(<4 x i32> %v, ptr %p) !dbg !30 {
; CHECK-LABEL: lane:
; CHECK:         paddd %xmm0, %xmm1
; CHECK:         #DEBUG_VALUE: lane:r <- undef
; CHECK-NOT:     #DEBUG_VALUE: lane:r
; CHECK:         movdqa %xmm0, (%rdi)
  %r = add <4 x i32> %v, <i32 1, i32 2, i32 3, i32 4>, !dbg !32
    #dbg_value(<4 x i32> %r, !31, !DIExpression(), !32)
  %s = shufflevector <4 x i32> %r, <4 x i32> poison, <4 x i32> zeroinitializer, !dbg !32
  store <4 x i32> %s, ptr %p, !dbg !32
  ret void, !dbg !32
}

; All bits of %r are used, so replacing it by %x keeps its debug value.
define i32 @all_demanded(i8 %b, i32 %y) !dbg !40 {
; CHECK-LABEL: all_demanded:
; CHECK:         movzbl %dil, %eax
; CHECK:         #DEBUG_VALUE: all_demanded:r <- $eax
  %x = zext i8 %b to i32, !dbg !42
  %r = and i32 %x, 255, !dbg !42
    #dbg_value(i32 %r, !41, !DIExpression(), !42)
  %s = mul i32 %r, %y, !dbg !42
  ret i32 %s, !dbg !42
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, isOptimized: true, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: !{})
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = !DICompositeType(tag: DW_TAG_array_type, baseType: !4, size: 128, flags: DIFlagVector, elements: !{!6})
!6 = !DISubrange(count: 4)
!10 = distinct !DISubprogram(name: "replaced", type: !3, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocalVariable(name: "r", scope: !10, type: !4)
!12 = !DILocation(line: 1, scope: !10)
!20 = distinct !DISubprogram(name: "in_place", type: !3, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!21 = !DILocalVariable(name: "r", scope: !20, type: !4)
!22 = !DILocation(line: 1, scope: !20)
!30 = distinct !DISubprogram(name: "lane", type: !3, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!31 = !DILocalVariable(name: "r", scope: !30, type: !5)
!32 = !DILocation(line: 1, scope: !30)
!40 = distinct !DISubprogram(name: "all_demanded", type: !3, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!41 = !DILocalVariable(name: "r", scope: !40, type: !4)
!42 = !DILocation(line: 1, scope: !40)
