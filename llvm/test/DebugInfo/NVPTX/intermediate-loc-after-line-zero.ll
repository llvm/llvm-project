; RUN: llc -O0 < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -mattr=+ptx72 \
; RUN:   | FileCheck %s

;; Check that every .loc of an instruction with irlayers is followed by its
;; .loc_intermediate, including a .loc that repeats an earlier one. The second
;; add repeats ".loc 1 10 5" because the mul before it has no DebugLoc and gets
;; ".loc 1 0".

target triple = "nvptx64-nvidia-cuda"

define i32 @after_line_zero(i32 %a, i32 %b) !dbg !5 {
entry:
  %x = add i32 %a, %b, !dbg !20
  br label %next, !dbg !20

next:
  %y = mul i32 %x, %b
  %z = add i32 %y, %a, !dbg !20
  ret i32 %z, !dbg !20
}

; CHECK-LABEL: after_line_zero
; CHECK:      .loc 1 10 5
; CHECK-NEXT: .loc_intermediate [[FILE:[0-9]+]] 100 1
; CHECK-NEXT: add.s32
; CHECK:      .loc 1 0
; CHECK-NEXT: mul.lo.s32
; CHECK-NEXT: .loc 1 10 5
; CHECK-NEXT: .loc_intermediate [[FILE]] 100 1
; CHECK-NEXT: add.s32

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.cu", directory: "/test")
!2 = !{i32 7, !"Dwarf Version", i32 2}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "after_line_zero", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!10 = !DIFile(filename: "intermediate.ir", directory: ".", checksumkind: CSK_MD5, checksum: "0123456789abcdef0123456789abcdef", source: "intermediate ir text")
!11 = !DILayerLocList(!12)
!12 = !DILayerLoc(line: 100, column: 1, file: !10, kind: "ir")
!20 = !DILocation(line: 10, column: 5, scope: !5, irlayers: !11)
