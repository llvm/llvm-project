; RUN: llc -global-isel=0 -verify-machineinstrs -mtriple=amdgpu9.00 < %s | FileCheck %s
; RUN: llc -global-isel -verify-machineinstrs -mtriple=amdgpu9.00 < %s | FileCheck %s

; Without a trap handler, a trap at the end of a block without successors
; becomes s_endpgm. A trailing debug record must not cause a block split and
; an s_cbranch_execnz, and it stays before the s_endpgm.

define amdgpu_cs void @trap_debug() !dbg !4 {
; CHECK-LABEL: trap_debug:
; CHECK-NOT:   s_cbranch_execnz
; CHECK:       s_endpgm
  call void @llvm.trap(), !dbg !7
    #dbg_value(i32 0, !5, !DIExpression(), !7)
  unreachable
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "endpgm-trap-debug.ll", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: !{})
!4 = distinct !DISubprogram(name: "trap_debug", scope: !1, file: !1, type: !3, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DILocalVariable(name: "x", scope: !4, file: !1, type: !6)
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = !DILocation(line: 1, scope: !4)
