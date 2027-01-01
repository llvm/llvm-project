; RUN: llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_KHR_bfloat16 %s -o - \
; RUN:   | FileCheck %s --implicit-check-not=OpTypeFloat --implicit-check-not=DebugValue
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_KHR_bfloat16 %s -o - -filetype=obj | spirv-val %}

; half and bfloat are both 16-bit DW_ATE_float types, so a DIBasicType cannot
; tell them apart. The constant of a #dbg_value only carries the bits, so it
; is typed with a 16-bit float type the module already declares.
;
; The module declares both types, bfloat first. The first one declared is
; used, so both constants are typed as bfloat.

; CHECK: %[[#EXT:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; CHECK: %[[#HALF_NAME:]] = OpString "half_var"
; CHECK: %[[#BFLOAT_NAME:]] = OpString "bfloat_var"
; CHECK: %[[#BFLOAT:]] = OpTypeFloat 16 0{{$}}
; CHECK: OpTypeFloat 16{{$}}
; CHECK: %[[#HALF_VAR:]] = OpExtInst %[[#]] %[[#EXT]] DebugLocalVariable %[[#HALF_NAME]]
; CHECK: %[[#BFLOAT_VAR:]] = OpExtInst %[[#]] %[[#EXT]] DebugLocalVariable %[[#BFLOAT_NAME]]
; 1.5 is 0x3E00 (15872) as a half and 0x3FC0 (16320) as a bfloat.
; CHECK: %[[#HALF_CONST:]] = OpConstant %[[#BFLOAT]] 15872{{$}}
; CHECK: %[[#BFLOAT_CONST:]] = OpConstant %[[#BFLOAT]] 16320{{$}}
; CHECK: OpFunction
; CHECK: OpExtInst %[[#]] %[[#EXT]] DebugValue %[[#HALF_VAR]] %[[#HALF_CONST]]
; CHECK: OpExtInst %[[#]] %[[#EXT]] DebugValue %[[#BFLOAT_VAR]] %[[#BFLOAT_CONST]]

define spir_func void @f(bfloat %b, half %h) !dbg !5 {
entry:
    #dbg_value(half 0xH3E00, !9, !DIExpression(), !11)
    #dbg_value(bfloat 0xR3FC0, !10, !DIExpression(), !11)
  ret void, !dbg !11
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "debug-value-constant-bfloat-half.c", directory: "/src")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !6)
!5 = distinct !DISubprogram(name: "f", linkageName: "f", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!6 = !{null, !8, !7}
!7 = !DIBasicType(name: "_Float16", size: 16, encoding: DW_ATE_float)
!8 = !DIBasicType(name: "__bf16", size: 16, encoding: DW_ATE_float)
!9 = !DILocalVariable(name: "half_var", scope: !5, file: !1, line: 2, type: !7)
!10 = !DILocalVariable(name: "bfloat_var", scope: !5, file: !1, line: 3, type: !8)
!11 = !DILocation(line: 4, column: 3, scope: !5)
