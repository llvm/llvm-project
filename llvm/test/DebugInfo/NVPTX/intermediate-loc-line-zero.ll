; RUN: llc -O0 < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -mattr=+ptx72 \
; RUN:   | FileCheck %s

;; An instruction at line 0 that follows a line-0 row gets no .loc of its own:
;; the row is not repeated. Its layer list can still differ from the previous
;; instruction's, and then it needs its own .loc_intermediate. This holds
;; whether the line-0 locations differ only in their layers (second store), in
;; their column (third store) or in their scope (fourth store).

target triple = "nvptx64-nvidia-cuda"

define void @line_zero(ptr %p, ptr %q) !dbg !5 {
  store i32 1, ptr %p, align 4, !dbg !20
  store i32 2, ptr %q, align 4, !dbg !21
  store i32 3, ptr %p, align 4, !dbg !22
  store i32 4, ptr %q, align 4, !dbg !23
  store i32 5, ptr %p, align 4, !dbg !24
  ret void, !dbg !24
}

; CHECK-LABEL: line_zero
; CHECK:      .loc 1 0 0
; CHECK-NEXT: .loc_intermediate [[FILE:[0-9]+]] 101 1
; CHECK-NEXT: st.b32 [%rd1], 1;
; CHECK-NEXT: .loc_intermediate [[FILE]] 102 1
; CHECK-NEXT: st.b32 [%rd2], 2;
; CHECK-NEXT: .loc_intermediate [[FILE]] 103 1
; CHECK-NEXT: st.b32 [%rd1], 3;
; CHECK:      .loc_intermediate [[FILE]] 104 1
; CHECK-NEXT: st.b32 [%rd2], 4;
; CHECK:      .loc 1 9 1
; CHECK-NEXT: .loc_intermediate [[FILE]] 105 1

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.cu", directory: "/test")
!2 = !{i32 7, !"Dwarf Version", i32 2}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "line_zero", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = distinct !DILexicalBlock(scope: !5, file: !1, line: 3, column: 1)
!10 = !DIFile(filename: "intermediate.ir", directory: ".", checksumkind: CSK_MD5, checksum: "0123456789abcdef0123456789abcdef", source: "intermediate ir text")
!11 = !DILayerLocList(!31)
!12 = !DILayerLocList(!32)
!13 = !DILayerLocList(!33)
!14 = !DILayerLocList(!34)
!15 = !DILayerLocList(!35)
!31 = !DILayerLoc(line: 101, column: 1, file: !10, kind: "ir")
!32 = !DILayerLoc(line: 102, column: 1, file: !10, kind: "ir")
!33 = !DILayerLoc(line: 103, column: 1, file: !10, kind: "ir")
!34 = !DILayerLoc(line: 104, column: 1, file: !10, kind: "ir")
!35 = !DILayerLoc(line: 105, column: 1, file: !10, kind: "ir")
!20 = !DILocation(line: 0, scope: !5, irlayers: !11)
!21 = !DILocation(line: 0, scope: !5, irlayers: !12)
!22 = !DILocation(line: 0, column: 7, scope: !5, irlayers: !13)
!23 = !DILocation(line: 0, scope: !8, irlayers: !14)
!24 = !DILocation(line: 9, column: 1, scope: !5, irlayers: !15)
