; RUN: llc --verify-machineinstrs --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV
; RUN: %if spirv-tools %{ llc --verify-machineinstrs --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; A struct, class, or union lowers to DebugTypeComposite, with one
; DebugTypeMember per data member. Members carry no Parent operand and are
; emitted before the composite that lists them. A forward-declared composite
; emits DebugInfoNone for Size and no members. Tag is 1 for a structure.

; CHECK-SPIRV: %[[#ext:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; CHECK-SPIRV-DAG: %[[#void:]] = OpTypeVoid
; CHECK-SPIRV-DAG: %[[#i32:]] = OpTypeInt 32 0
; CHECK-SPIRV-DAG: %[[#str_int:]] = OpString "int"
; CHECK-SPIRV-DAG: %[[#str_float:]] = OpString "float"
; CHECK-SPIRV-DAG: %[[#str_S:]] = OpString "S"
; CHECK-SPIRV-DAG: %[[#str_a:]] = OpString "a"
; CHECK-SPIRV-DAG: %[[#str_b:]] = OpString "b"
; CHECK-SPIRV-DAG: %[[#str_Fwd:]] = OpString "Fwd"
; CHECK-SPIRV-DAG: %[[#str_Wide:]] = OpString "Wide"
; CHECK-SPIRV-DAG: %[[#str_ok:]] = OpString "ok"
; CHECK-SPIRV-DAG: %[[#str_huge:]] = OpString "huge"
; CHECK-SPIRV-DAG: %[[#str_Big:]] = OpString "Big"
; CHECK-SPIRV-DAG: %[[#str_wide:]] = OpString "wide"
; CHECK-SPIRV-DAG: %[[#c0:]] = OpConstant %[[#i32]] 0{{$}}
; CHECK-SPIRV-DAG: %[[#c1:]] = OpConstant %[[#i32]] 1{{$}}
; CHECK-SPIRV-DAG: %[[#c32:]] = OpConstant %[[#i32]] 32{{$}}
; CHECK-SPIRV-DAG: %[[#c64:]] = OpConstant %[[#i32]] 64{{$}}
; CHECK-SPIRV-DAG: %[[#c16:]] = OpConstant %[[#i32]] 16{{$}}
; CHECK-SPIRV-DAG: %[[#dbgnone:]] = OpExtInst %[[#void]] %[[#ext]] DebugInfoNone
; CHECK-SPIRV-DAG: %[[#ds:]] = OpExtInst %[[#void]] %[[#ext]] DebugSource
; CHECK-SPIRV-DAG: %[[#cu:]] = OpExtInst %[[#void]] %[[#ext]] DebugCompilationUnit
; CHECK-SPIRV-DAG: %[[#basic_int:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeBasic %[[#str_int]]
; CHECK-SPIRV-DAG: %[[#basic_float:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeBasic %[[#str_float]]
; CHECK-SPIRV-DAG: %[[#member_a:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeMember %[[#str_a]] %[[#basic_int]] %[[#ds]] %[[#]] %[[#c0]] %[[#c0]] %[[#c32]] %[[#c0]]{{$}}
; CHECK-SPIRV-DAG: %[[#member_b:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeMember %[[#str_b]] %[[#basic_float]] %[[#ds]] %[[#]] %[[#c0]] %[[#c32]] %[[#c32]] %[[#c0]]{{$}}
; CHECK-SPIRV-DAG: OpExtInst %[[#void]] %[[#ext]] DebugTypeComposite %[[#str_S]] %[[#c1]] %[[#ds]] %[[#]] %[[#c0]] %[[#cu]] %[[#]] %[[#c64]] %[[#c0]] %[[#member_a]] %[[#member_b]]{{$}}
; A forward declaration carries FlagFwdDecl (16) in its Flags operand.
; CHECK-SPIRV-DAG: OpExtInst %[[#void]] %[[#ext]] DebugTypeComposite %[[#str_Fwd]] %[[#c1]] %[[#ds]] %[[#]] %[[#c0]] %[[#cu]] %[[#]] %[[#dbgnone]] %[[#c16]]{{$}}

; A member whose Offset does not fit in 32 bits is dropped, and the composite
; still emits with its other members.
; CHECK-SPIRV-DAG: %[[#member_ok:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeMember %[[#str_ok]] %[[#basic_int]] %[[#ds]] %[[#]] %[[#c0]] %[[#c0]] %[[#c32]] %[[#c0]]{{$}}
; CHECK-SPIRV-DAG: OpExtInst %[[#void]] %[[#ext]] DebugTypeComposite %[[#str_Wide]] %[[#c1]] %[[#ds]] %[[#]] %[[#c0]] %[[#cu]] %[[#]] %[[#c64]] %[[#c0]] %[[#member_ok]]{{$}}
; CHECK-SPIRV-NOT: DebugTypeMember %[[#str_huge]]
; CHECK-SPIRV-NOT: DebugTypeComposite %[[#str_Big]]
; CHECK-SPIRV-NOT: DebugTypeBasic %[[#str_wide]]

define spir_func void @test() !dbg !13 {
entry:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!1, !2}

!0 = distinct !DICompileUnit(language: DW_LANG_HLSL, file: !3, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, retainedTypes: !4)
!1 = !{i32 7, !"Dwarf Version", i32 5}
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DIFile(filename: "composite.hlsl", directory: "/src")
!4 = !{!5, !12, !16, !20, !21}
!5 = !DICompositeType(tag: DW_TAG_structure_type, name: "S", file: !3, line: 1, size: 64, elements: !6)
!6 = !{!7, !9}
!7 = !DIDerivedType(tag: DW_TAG_member, name: "a", file: !3, line: 2, baseType: !8, size: 32)
!8 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!9 = !DIDerivedType(tag: DW_TAG_member, name: "b", file: !3, line: 3, baseType: !10, size: 32, offset: 32)
!10 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!12 = !DICompositeType(tag: DW_TAG_structure_type, name: "Fwd", file: !3, line: 5, flags: DIFlagFwdDecl)
!16 = !DICompositeType(tag: DW_TAG_structure_type, name: "Wide", file: !3, line: 7, size: 64, elements: !17)
!17 = !{!18, !19}
!18 = !DIDerivedType(tag: DW_TAG_member, name: "ok", file: !3, line: 8, baseType: !8, size: 32)
!19 = !DIDerivedType(tag: DW_TAG_member, name: "huge", file: !3, line: 9, baseType: !8, size: 32, offset: 8589934592)
!20 = !DICompositeType(tag: DW_TAG_structure_type, name: "Big", file: !3, line: 11, size: 12884901919)
!21 = !DIBasicType(name: "wide", size: 4294967296, encoding: DW_ATE_unsigned)
!13 = distinct !DISubprogram(name: "test", scope: !3, file: !3, line: 10, type: !14, scopeLine: 10, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!14 = !DISubroutineType(types: !15)
!15 = !{null}
