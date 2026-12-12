; Test the debug info location of z/OS thread-local variables.
; A variable that is not thread-local keeps the plain DW_OP_addr.
;
; RUN: llc < %s -mtriple=s390x-ibm-zos | FileCheck %s

@x = hidden thread_local global i32 0, align 4, !dbg !0
@y = thread_local global i32 1, align 4, !dbg !5
@s = internal thread_local global i32 0, align 4, !dbg !7
@g = hidden global i32 1, align 4, !dbg !9

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!12, !13}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !3, line: 1, type: !4, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C11, file: !3, producer: "clang version 24.0.0git", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !11, splitDebugInlining: false, nameTableKind: None)
!3 = !DIFile(filename: "zos-tls-dwarf.c", directory: "")
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = !DIGlobalVariableExpression(var: !6, expr: !DIExpression())
!6 = distinct !DIGlobalVariable(name: "y", scope: !2, file: !3, line: 2, type: !4, isLocal: false, isDefinition: true)
!7 = !DIGlobalVariableExpression(var: !8, expr: !DIExpression())
!8 = distinct !DIGlobalVariable(name: "s", scope: !2, file: !3, line: 3, type: !4, isLocal: true, isDefinition: true)
!9 = !DIGlobalVariableExpression(var: !10, expr: !DIExpression())
!10 = distinct !DIGlobalVariable(name: "g", scope: !2, file: !3, line: 4, type: !4, isLocal: false, isDefinition: true)
!11 = !{!0, !5, !7, !9}
!12 = !{i32 7, !"Dwarf Version", i32 4}
!13 = !{i32 2, !"Debug Info Version", i32 3}

; CHECK: D_INFO CATTR ALIGN(3),FILL(0),NOLOAD,RENT,REMOVABLE,RMODE(64)

; CHECK:      * DW_AT_location
; CHECK-NEXT: DC XL1'0A'
; CHECK-NEXT: DC XL1'03'
; CHECK-NEXT: DC AD(x)
; CHECK-NEXT: DC XL1'9B'

; CHECK:      * DW_AT_location
; CHECK-NEXT: DC XL1'0A'
; CHECK-NEXT: DC XL1'03'
; CHECK-NEXT: DC AD(y)
; CHECK-NEXT: DC XL1'9B'

; CHECK:      * DW_AT_location
; CHECK-NEXT: DC XL1'0A'
; CHECK-NEXT: DC XL1'03'
; CHECK-NEXT: DC AD(s)
; CHECK-NEXT: DC XL1'9B'

; Not thread-local:
; CHECK:      * DW_AT_location
; CHECK-NEXT: DC XL1'09'
; CHECK-NEXT: DC XL1'03'
; CHECK-NEXT: DC AD(g)
