; RUN: opt -passes=ipsccp -S < %s | FileCheck %s

; Two compile units describe the same inline variable. A smaller variable
; can also have an empty expression but must not get the whole initializer.
@x = internal global i32 42, !dbg !7, !dbg !9, !dbg !11, !dbg !13, !dbg !17

; CHECK-NOT: @x =
; CHECK: !DIGlobalVariableExpression(var: ![[X1:[0-9]+]], expr: !DIExpression(DW_OP_constu, 42, DW_OP_stack_value))
; CHECK: ![[X1]] = distinct !DIGlobalVariable(name: "x"
; CHECK: !DIGlobalVariableExpression(var: ![[BYTE:[0-9]+]], expr: !DIExpression())
; CHECK: ![[BYTE]] = distinct !DIGlobalVariable(name: "byte"
; CHECK: !DIGlobalVariableExpression(var: ![[PART:[0-9]+]], expr: !DIExpression(DW_OP_LLVM_fragment, 0, 16))
; CHECK: ![[PART]] = distinct !DIGlobalVariable(name: "part"
; CHECK: !DIGlobalVariableExpression(var: ![[X2:[0-9]+]], expr: !DIExpression(DW_OP_constu, 42, DW_OP_stack_value))
; CHECK: ![[X2]] = distinct !DIGlobalVariable(name: "x"

; The pointee's size matches @x. The pointer has no explicit size.
; CHECK: !DIGlobalVariableExpression(var: ![[PTR:[0-9]+]], expr: !DIExpression())
; CHECK: ![[PTR]] = distinct !DIGlobalVariable(name: "ptr"

!llvm.dbg.cu = !{!0, !1}
!llvm.module.flags = !{!2}
!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !3, emissionKind: FullDebug, globals: !4)
!1 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !3, emissionKind: FullDebug, globals: !5)
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DIFile(filename: "x.h", directory: "")
!4 = !{!7, !9, !11}
!5 = !{!13, !17}
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = !DIGlobalVariableExpression(var: !8, expr: !DIExpression())
!8 = distinct !DIGlobalVariable(name: "x", scope: !0, type: !6, isDefinition: true)
!9 = !DIGlobalVariableExpression(var: !10, expr: !DIExpression())
!10 = distinct !DIGlobalVariable(name: "byte", scope: !0, type: !15, isDefinition: true)
!11 = !DIGlobalVariableExpression(var: !12, expr: !DIExpression(DW_OP_LLVM_fragment, 0, 16))
!12 = distinct !DIGlobalVariable(name: "part", scope: !0, type: !6, isDefinition: true)
!13 = !DIGlobalVariableExpression(var: !14, expr: !DIExpression())
!14 = distinct !DIGlobalVariable(name: "x", scope: !1, type: !16, isDefinition: true)
!15 = !DIBasicType(name: "unsigned char", size: 8, encoding: DW_ATE_unsigned_char)
!16 = !DIDerivedType(tag: DW_TAG_typedef, name: "Count", baseType: !6)
!17 = !DIGlobalVariableExpression(var: !18, expr: !DIExpression())
!18 = distinct !DIGlobalVariable(name: "ptr", scope: !1, type: !19, isDefinition: true)
!19 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !6)
