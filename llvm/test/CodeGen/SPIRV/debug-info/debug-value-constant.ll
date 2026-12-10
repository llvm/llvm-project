; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --asm-verbose=0 --spirv-ext=+SPV_KHR_non_semantic_info %s -o - | FileCheck %s --implicit-check-not="OpCapability Int8" --implicit-check-not="OpCapability Int16" --implicit-check-not="OpCapability Int64" --implicit-check-not="OpCapability Float16" --implicit-check-not="OpCapability Float64"
; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --asm-verbose=0 --spirv-ext=+SPV_KHR_non_semantic_info %s -o - | FileCheck %s --check-prefix=UNIQUE
; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --asm-verbose=0 --spirv-ext=+SPV_KHR_non_semantic_info %s -o - | FileCheck %s --check-prefix=DROPPED
; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --asm-verbose=0 --spirv-ext=+SPV_KHR_non_semantic_info %s -o - | FileCheck %s --check-prefix=DEDUP
; RUN: %if spirv-tools %{ llc --verify-machineinstrs --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; A constant assignment names an OpConstant, which satisfies DebugValue's
; requirement that its Value operand be the result id of a non-debug
; instruction. Machine IR stores the constant as an untyped immediate, so the
; type comes from the variable and the id is emitted at module scope, which
; every function body follows.
;
; A boolean is spelled OpConstantTrue or OpConstantFalse of OpTypeBool rather
; than OpConstant, and both share the one OpTypeBool.
; An omitted Boolean size must still preserve the constant's truth value.
;
; A location operand wider than 64 bits is narrowed before entering the
; handler's 64-bit type-and-value key. An unsupported expression is rejected
; before its wider floating-point payload is read.
; A negative integer location narrower than its variable is sign-extended by
; MachineIRBuilder, so IR collection must use that same value for the lookup.
;
; A non-semantic instruction can be removed from a module without changing it,
; so debug info must not make the module require something it otherwise would
; not. OpTypeInt 8, OpTypeInt 16, OpTypeInt 64, OpTypeFloat 16 and OpTypeFloat 64 each
; oblige the module to declare a capability, and spirv-val rejects the module
; without it, so a narrow or wide constant the module does not already define
; is dropped instead. The implicit-check-not options on the first RUN line
; assert that none of the four is added. OpTypeBool and the 32-bit scalars
; carry no such requirement and are created freely. OpTypeFloat takes no
; signedness operand, so creating the 32-bit float exercises a shape the
; integer path cannot.

; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#C42:]] = OpConstant %[[#I32]] 42{{ *$}}
; CHECK-DAG: %[[#CNEG:]] = OpConstant %[[#I32]] 4294967295{{ *$}}
; CHECK-DAG: %[[#F32:]] = OpTypeFloat 32{{ *$}}
; CHECK-DAG: %[[#F32C:]] = OpConstant %[[#F32]] 1{{ *$}}
; CHECK-DAG: %[[#BOOL:]] = OpTypeBool
; Both constants naming one %[[#BOOL]] is what says the handler reuses the type
; it emitted rather than adding a second OpTypeBool per constant. The UNIQUE
; prefix scans from the top of the output, so the COUNT-1 and NOT pair below
; fails on a duplicate, which a CHECK-DAG group cannot.
; CHECK-DAG: %[[#TRUE:]] = OpConstantTrue %[[#BOOL]]
; CHECK-DAG: %[[#FALSE:]] = OpConstantFalse %[[#BOOL]]

; UNIQUE-COUNT-1: OpTypeBool
; UNIQUE-NOT: OpTypeBool

; A constant assignment whose value collides with one the handler emits for its
; own use must reuse it rather than declare a second. 100 is the
; DebugInfoVersion operand of DebugCompilationUnit, and it is emitted well
; before the assignment that also wants it, so this needs its own FileCheck
; pass to keep the negative region running to end of file.
; DEDUP-COUNT-1: OpConstant %[[#]] 100{{ *$}}
; DEDUP-NOT: OpConstant %[[#]] 100{{ *$}}
; CHECK-DAG: %[[#NEGNAME:]] = OpString "negative"
; CHECK-DAG: %[[#TINYNAME:]] = OpString "tiny"
; CHECK-DAG: %[[#NARROWNAME:]] = OpString "narrow"
; CHECK-DAG: %[[#WIDENAME:]] = OpString "wide"
; CHECK-DAG: %[[#HALFNAME:]] = OpString "half"
; CHECK-DAG: %[[#DOUBLENAME:]] = OpString "double"
; CHECK-DAG: %[[#UNSIZEDYESNAME:]] = OpString "unsized_yes"
; CHECK-DAG: %[[#UNSIZEDNONAME:]] = OpString "unsized_no"
; CHECK-DAG: %[[#WIDESOURCENAME:]] = OpString "wide_source"
; CHECK-DAG: %[[#WIDEFLOATNAME:]] = OpString "wide_float_location"
; CHECK-DAG: %[[#WIDENEDNEGNAME:]] = OpString "widened_negative"
; CHECK-DAG: %[[#VERSIONNAME:]] = OpString "collides_with_version"
; CHECK-DAG: %[[#F32NAME:]] = OpString "single"
; CHECK-DAG: %[[#C100:]] = OpConstant %[[#I32]] 100{{ *$}}
; CHECK-DAG: %[[#NEGVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#NEGNAME]]
; The narrow and wide variables still get a DebugLocalVariable. Only the
; binding to their value is dropped, since naming it would need a type the
; module does not have. The DROPPED prefix below asserts that: it captures the
; four ids from the module section, which precedes every function body, so its
; negative region covers all of them.
; CHECK-DAG: OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#TINYNAME]]
; CHECK-DAG: OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#NARROWNAME]]
; CHECK-DAG: OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#WIDENAME]]
; CHECK-DAG: OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#HALFNAME]]
; CHECK-DAG: OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#DOUBLENAME]]

; DROPPED-DAG: %[[#DTINYNAME:]] = OpString "tiny"
; DROPPED-DAG: %[[#DNARROWNAME:]] = OpString "narrow"
; DROPPED-DAG: %[[#DWIDENAME:]] = OpString "wide"
; DROPPED-DAG: %[[#DHALFNAME:]] = OpString "half"
; DROPPED-DAG: %[[#DDOUBLENAME:]] = OpString "double"
; DROPPED-DAG: %[[#DTINY:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#DTINYNAME]]
; DROPPED-DAG: %[[#DNARROW:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#DNARROWNAME]]
; DROPPED-DAG: %[[#DWIDE:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#DWIDENAME]]
; DROPPED-DAG: %[[#DHALF:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#DHALFNAME]]
; DROPPED-DAG: %[[#DDOUBLE:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#DDOUBLENAME]]
; DROPPED-NOT: DebugValue %[[#DTINY]]
; DROPPED-NOT: DebugValue %[[#DNARROW]]
; DROPPED-NOT: DebugValue %[[#DWIDE]]
; DROPPED-NOT: DebugValue %[[#DHALF]]
; DROPPED-NOT: DebugValue %[[#DDOUBLE]]
; CHECK-DAG: %[[#UNSIZEDYESVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#UNSIZEDYESNAME]]
; CHECK-DAG: %[[#UNSIZEDNOVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#UNSIZEDNONAME]]
; CHECK-DAG: %[[#WIDESOURCEVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#WIDESOURCENAME]]
; CHECK-DAG: %[[#WIDEFLOATVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#WIDEFLOATNAME]]
; CHECK-DAG: %[[#WIDENEDNEGVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#WIDENEDNEGNAME]]
; CHECK-DAG: %[[#F32VAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#F32NAME]]
; CHECK-DAG: %[[#VERSIONVAR:]] = OpExtInst %[[#]] %[[#]] DebugLocalVariable %[[#VERSIONNAME]]

; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#]] %[[#C42]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#]] %[[#TRUE]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#]] %[[#FALSE]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#NEGVAR]] %[[#CNEG]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#UNSIZEDYESVAR]] %[[#TRUE]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#UNSIZEDNOVAR]] %[[#FALSE]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#WIDESOURCEVAR]] %[[#C42]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#WIDENEDNEGVAR]] %[[#CNEG]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#F32VAR]] %[[#F32C]]
; CHECK: OpExtInst %[[#]] %[[#]] DebugValue %[[#VERSIONVAR]] %[[#C100]]
; CHECK-NOT: DebugValue %[[#WIDEFLOATVAR]]

target triple = "spirv64-unknown-unknown"

define spir_func i32 @constant_value(i32 %x) !dbg !5 {
entry:
    #dbg_value(i32 42, !9, !DIExpression(), !10)
    #dbg_value(i1 true, !11, !DIExpression(), !10)
    #dbg_value(i1 false, !12, !DIExpression(), !10)
    #dbg_value(i32 -1, !13, !DIExpression(), !10)
    #dbg_value(i8 3, !32, !DIExpression(), !10)
    #dbg_value(i16 7, !14, !DIExpression(), !10)
    #dbg_value(i64 1234605616436508552, !15, !DIExpression(), !10)
    #dbg_value(half 0xH3C00, !16, !DIExpression(), !10)
    #dbg_value(double 1.000000e+00, !17, !DIExpression(), !10)
    #dbg_value(i1 true, !22, !DIExpression(), !10)
    #dbg_value(i1 false, !23, !DIExpression(), !10)
    #dbg_value(i128 18446744073709551658, !25, !DIExpression(), !10)
    #dbg_value(i16 -1, !27, !DIExpression(), !10)
    #dbg_value(float 1.000000e+00, !30, !DIExpression(), !10)
    #dbg_value(i32 100, !31, !DIExpression(), !10)
    #dbg_value(fp128 0xL00000000000000003FFF000000000000, !26, !DIExpression(DW_OP_LLVM_convert, 64, DW_ATE_unsigned), !10)
  ret i32 %x, !dbg !10
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "debug-value-constant.c", directory: "/src")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !6)
!6 = !{!7, !7}
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = distinct !DISubprogram(name: "constant_value", linkageName: "constant_value", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!8 = !DIBasicType(name: "bool", size: 8, encoding: DW_ATE_boolean)
!9 = !DILocalVariable(name: "constant", scope: !5, file: !1, line: 2, type: !7)
!10 = !DILocation(line: 3, column: 3, scope: !5)
!11 = !DILocalVariable(name: "yes", scope: !5, file: !1, line: 4, type: !8)
!12 = !DILocalVariable(name: "no", scope: !5, file: !1, line: 5, type: !8)
!13 = !DILocalVariable(name: "negative", scope: !5, file: !1, line: 6, type: !7)
!14 = !DILocalVariable(name: "narrow", scope: !5, file: !1, line: 7, type: !18)
!15 = !DILocalVariable(name: "wide", scope: !5, file: !1, line: 8, type: !19)
!16 = !DILocalVariable(name: "half", scope: !5, file: !1, line: 9, type: !20)
!17 = !DILocalVariable(name: "double", scope: !5, file: !1, line: 10, type: !21)
!18 = !DIBasicType(name: "short", size: 16, encoding: DW_ATE_signed)
!19 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!20 = !DIBasicType(name: "half", size: 16, encoding: DW_ATE_float)
!21 = !DIBasicType(name: "double", size: 64, encoding: DW_ATE_float)
!22 = !DILocalVariable(name: "unsized_yes", scope: !5, file: !1, line: 11, type: !24)
!23 = !DILocalVariable(name: "unsized_no", scope: !5, file: !1, line: 12, type: !24)
!24 = !DIBasicType(name: "unsized_bool", encoding: DW_ATE_boolean)
!25 = !DILocalVariable(name: "wide_source", scope: !5, file: !1, line: 13, type: !7)
!26 = !DILocalVariable(name: "wide_float_location", scope: !5, file: !1, line: 14, type: !21)
!27 = !DILocalVariable(name: "widened_negative", scope: !5, file: !1, line: 15, type: !28)
!28 = !DIBasicType(name: "another int", size: 32, encoding: DW_ATE_signed)
!29 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!30 = !DILocalVariable(name: "single", scope: !5, file: !1, line: 16, type: !29)
!31 = !DILocalVariable(name: "collides_with_version", scope: !5, file: !1, line: 17, type: !7)
!32 = !DILocalVariable(name: "tiny", scope: !5, file: !1, line: 18, type: !33)
!33 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
