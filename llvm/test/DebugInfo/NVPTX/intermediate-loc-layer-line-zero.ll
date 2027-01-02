; RUN: llc -O0 < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -mattr=+ptx72 \
; RUN:   | FileCheck %s

;; Check that a DILayerLoc whose own line is 0 is printed like any other, so
;; the consumer sees that this layer has no line for the instruction. The
;; DILocation is at line 10; its other DILayerLoc is at line 7.

target triple = "nvptx64-nvidia-cuda"

define void @layer_line_zero(ptr %p) !dbg !5 {
  store i32 1, ptr %p, align 4, !dbg !20
  ret void, !dbg !20
}

; CHECK-LABEL: layer_line_zero
; CHECK:      .loc 1 10 5
; CHECK-NEXT: .loc_intermediate {{[0-9]+}} 0 0
; CHECK-NEXT: .loc_intermediate {{[0-9]+}} 7 3
; CHECK-NEXT: st.b32

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.cu", directory: "/test")
!2 = !{i32 7, !"Dwarf Version", i32 2}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "layer_line_zero", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!9 = !DIFile(filename: "high.ir", directory: ".", checksumkind: CSK_MD5, checksum: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", source: "high ir text")
!10 = !DIFile(filename: "low.ir", directory: ".", checksumkind: CSK_MD5, checksum: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", source: "low ir text")
!11 = !DILayerLocList(!12, !13)
!12 = !DILayerLoc(line: 0, file: !9, kind: "high ir")
!13 = !DILayerLoc(line: 7, column: 3, file: !10, kind: "low ir")
!20 = !DILocation(line: 10, column: 5, scope: !5, irlayers: !11)
