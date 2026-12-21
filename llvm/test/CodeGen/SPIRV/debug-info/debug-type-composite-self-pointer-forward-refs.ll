; RUN: llc --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV --implicit-check-not=DebugTypeMember
; RUN: %if spirv-tools %{ llc --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: llc --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_KHR_relaxed_extended_instruction -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=FWD
; RUN: %if spirv-tools %{ llc --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_KHR_relaxed_extended_instruction -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; struct S { int x; struct S *next; };
;
; Without SPV_KHR_relaxed_extended_instruction the back edge is in progress
; while S is open, so S lists only member x, and member next is not emitted.
; With the extension, the pointer is OpExtInstWithForwardRefsKHR naming S, and
; both members are emitted.

; CHECK-SPIRV: %[[#ext:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; CHECK-SPIRV-DAG: %[[#void:]] = OpTypeVoid
; CHECK-SPIRV-DAG: %[[#str_S:]] = OpString "S"
; CHECK-SPIRV-DAG: %[[#str_x:]] = OpString "x"
; CHECK-SPIRV: %[[#mem_x:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeMember %[[#str_x]]
; CHECK-SPIRV: %[[#comp:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeComposite %[[#str_S]] {{.*}} %[[#mem_x]]{{$}}
; CHECK-SPIRV: OpExtInst %[[#void]] %[[#ext]] DebugTypePointer %[[#comp]]

; FWD: OpExtension "SPV_KHR_relaxed_extended_instruction"
; FWD: %[[#ext:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; FWD-DAG: %[[#void:]] = OpTypeVoid
; FWD-DAG: %[[#str_S:]] = OpString "S"
; FWD-DAG: %[[#str_next:]] = OpString "next"
; FWD: %[[#ptr:]] = OpExtInstWithForwardRefsKHR %[[#void]] %[[#ext]] DebugTypePointer %[[#comp:]]
; FWD: %[[#mem_next:]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeMember %[[#str_next]] %[[#ptr]]
; FWD: %[[#comp]] = OpExtInst %[[#void]] %[[#ext]] DebugTypeComposite %[[#str_S]] {{.*}} %[[#mem_next]]

define spir_func void @test() !dbg !6 {
entry:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!1, !2}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !3, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, retainedTypes: !4)
!1 = !{i32 7, !"Dwarf Version", i32 5}
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DIFile(filename: "self-pointer.c", directory: "/src")

!4 = !{!5}
!5 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "S", file: !3, line: 1, size: 128, elements: !11)
!6 = distinct !DISubprogram(name: "test", scope: !3, file: !3, line: 5, type: !8, scopeLine: 5, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!8 = !DISubroutineType(types: !10)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !{null}
!11 = !{!12, !13}
!12 = !DIDerivedType(tag: DW_TAG_member, name: "x", file: !3, line: 2, baseType: !9, size: 32)
!13 = !DIDerivedType(tag: DW_TAG_member, name: "next", file: !3, line: 3, baseType: !14, size: 64, offset: 64)
!14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !5, size: 64, dwarfAddressSpace: 4)
