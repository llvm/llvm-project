; REQUIRES: x86-registered-target
;; The inherited critical edge must cause a real ThinLTO import. Supplying ext
;; with llvm-link would not exercise the import decision. Keep the ordinary hot
;; import budget below ext's size, but let the critical budget admit it.
;;
;; Keep the probe-native input and profile local to this test.
; RUN: rm -rf %t && split-file %s %t
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.txt -module-summary %t/input.ll -o %t/on.bc
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.txt -sample-profile-propagate-import-hints=false -module-summary %t/input.ll -o %t/off.bc
; RUN: opt -module-summary %t/ext.ll -o %t/ext.bc
; RUN: llvm-lto2 run -save-temps -o %t/on %t/on.bc %t/ext.bc -r=%t/on.bc,G,plx -r=%t/on.bc,ext, -r=%t/ext.bc,ext,pl -r=%t/ext.bc,sink, -import-instr-limit=1 -import-hot-multiplier=1 -import-critical-multiplier=1000
; RUN: llvm-dis %t/on.1.3.import.bc -o - | FileCheck %s --check-prefix=IMPORTED
; RUN: llvm-lto2 run -save-temps -o %t/off %t/off.bc %t/ext.bc -r=%t/off.bc,G,plx -r=%t/off.bc,ext, -r=%t/ext.bc,ext,pl -r=%t/ext.bc,sink, -import-instr-limit=1 -import-hot-multiplier=1 -import-critical-multiplier=1000
; RUN: llvm-dis %t/off.1.3.import.bc -o - | FileCheck %s --check-prefix=NOT-IMPORTED --implicit-check-not='define available_externally i64 @ext'
;;
; IMPORTED: define available_externally i64 @ext(i64
; NOT-IMPORTED: declare i64 @ext(i64)
;;
;--- profile.txt
G:2000:1000
 1: 1000
 2: 1000 R:1000
 !CFGChecksum: 1
R:2000:1000
 1: 1000
 2: ext:1000
  1: 1000
  !CFGChecksum: 3
  !Attributes: 2
 !CFGChecksum: 2

;--- input.ll
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  %r = call i64 @R(i64 %n), !dbg !7
  ret i64 %r
}

define internal i64 @R(i64 %n) #0 !dbg !9 {
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !10
  %r = call i64 @ext(i64 %n), !dbg !11
  ret i64 %r
}

declare i64 @ext(i64)
declare void @llvm.pseudoprobe(i64, i64, i32, i64)

attributes #0 = { "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!llvm.pseudo_probe_desc = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "a.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i64 -6455552227143004193, i64 1, !"G"}
!4 = !{i64 9084449867242398177, i64 2, !"R"}
!5 = distinct !DISubprogram(name: "G", file: !1, line: 1, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DILocation(line: 1, scope: !5)
!7 = !DILocation(line: 1, scope: !8)
;; Discriminator 186646551 encodes direct call probe 2.
!8 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646551)
!9 = distinct !DISubprogram(name: "R", file: !1, line: 2, type: !13, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0)
!10 = !DILocation(line: 2, scope: !9)
!11 = !DILocation(line: 2, scope: !12)
!12 = !DILexicalBlockFile(scope: !9, file: !1, discriminator: 186646551)
!13 = !DISubroutineType(types: !{})

;--- ext.ll
source_filename = "ext.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @ext(i64 %n) {
  call void @llvm.pseudoprobe(i64 -2953423517159131221, i64 1, i32 0, i64 -1)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  call void @sink(i64 %n)
  ret i64 %n
}

declare void @sink(i64)
declare void @llvm.pseudoprobe(i64, i64, i32, i64)
!llvm.pseudo_probe_desc = !{!0}
!0 = !{i64 -2953423517159131221, i64 3, !"ext"}
