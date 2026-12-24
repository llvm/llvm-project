; RUN: llc -mtriple=x86_64-unknown-linux-gnu %s -o %t -filetype=obj
; RUN: llvm-dwarfdump -debug-info %t | FileCheck %s --check-prefix=DEFAULT
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -preserve-hoisted-source-locations %s -o %t -filetype=obj
; RUN: llvm-dwarfdump -debug-info %t | FileCheck %s --check-prefix=PRESERVE

;; Check that DW_AT_producer names -preserve-hoisted-source-locations when the
;; option is set, and only then, so that debug info whose hoisted instructions
;; kept their locations can be recognized.

; DEFAULT:     DW_AT_producer
; DEFAULT-NOT: -preserve-hoisted-source-locations

; PRESERVE: DW_AT_producer{{.*}}-preserve-hoisted-source-locations

define void @f() !dbg !4 {
  ret void, !dbg !7
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, flags: "-g", runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.c", directory: "/tmp")
!2 = !{i32 2, !"Dwarf Version", i32 4}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
!7 = !DILocation(line: 2, column: 1, scope: !4)
