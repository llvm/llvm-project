; R is already inlined at call probe 2 in both G and H. G records R as a
; target even when [G:2 @ R] is absent. H's samples must not fill that gap.
; Check AppliedSamples, not final block weights: the loader can infer a block
; weight without applying any profile record to the inlined probe.
;
; RUN: split-file %s %t
; RUN: cat %t/other.txt %t/exact.txt > %t/both.txt
; DEFINE: %{post} = opt -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -sample-profile-preserve-orphaned-inlines -salvage-stale-profile=false \
; DEFINE:   -salvage-unused-profile=false -pass-remarks-analysis=sample-profile-impl \
; DEFINE:   -disable-output %t/post.ll
; RUN: llvm-profdata merge --sample --extbinary %t/both.txt -o %t/both.prof
; RUN: llvm-profdata merge --sample --extbinary %t/other.txt -o %t/other.prof
; RUN: llvm-profdata show --sample --show-sec-info-only %t/other.prof | FileCheck %s --check-prefix=LAYOUT
; Sort the remarks so the checks do not depend on function visitation order.
; DEFINE: %{exact} = sort | FileCheck %s --check-prefixes=COMMON,EXACT
; DEFINE: %{missing} = sort | FileCheck %s --check-prefixes=COMMON,MISSING
; RUN: %{post} -sample-profile-file=%t/both.txt 2>&1 | %{exact}
; RUN: %{post} -sample-profile-file=%t/both.prof 2>&1 | %{exact}
; RUN: %{post} -sample-profile-file=%t/other.txt 2>&1 | %{missing}
; RUN: %{post} -sample-profile-file=%t/other.prof 2>&1 | %{missing}
;
; LAYOUT: ProfileSummarySection {{.*}}Flags: {context}
; LAYOUT: FunctionMetadata {{.*}}Flags: {probe,attr}
; COMMON: a.c:11:0: Applied 100 samples from profile (ProbeId=1,
; EXACT: a.c:22:1: Applied 37 samples from profile (ProbeId=1,
; MISSING-NOT: a.c:22:1: Applied
; COMMON: a.c:22:2: Applied 700 samples from profile (ProbeId=1,
;
;--- other.txt
[G]:200:100
 1: 100
 2: 100 R:100
 !CFGChecksum: 1
[H]:1400:700
 1: 700
 2: 700 R:700
 !CFGChecksum: 1
[H:2 @ R]:700:700
 1: 700
 !CFGChecksum: 2
 !Attributes: 1

;--- exact.txt
[G:2 @ R]:37:37
 1: 37
 !CFGChecksum: 2
 !Attributes: 1

;--- post.ll
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define void @G() "use-sample-profile" !dbg !5 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !10
  ret void
}

; Keep H in the module so the extbinary reader loads [H:2 @ R] too. The
; two copies of R's probe use distinct source columns only to label remarks.
; Both lookups use the same caller probe ID (2) and callee probe ID (1).
define void @H() "use-sample-profile" !dbg !13 {
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !16
  ret void
}

declare void @llvm.pseudoprobe(i64, i64, i32, i64)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!llvm.pseudo_probe_desc = !{!3, !4, !12}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "a.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i64 -6455552227143004193, i64 1, !"G"}
!4 = !{i64 9084449867242398177, i64 2, !"R"}
!5 = distinct !DISubprogram(name: "G", file: !1, line: 11, type: !11, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DILocation(line: 11, scope: !5)
; Discriminator 186646551 encodes direct call probe 2.
!7 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646551)
!8 = distinct !DILocation(line: 12, scope: !7)
!9 = distinct !DISubprogram(name: "R", file: !1, line: 22, type: !11, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0)
!10 = !DILocation(line: 22, column: 1, scope: !9, inlinedAt: !8)
!11 = !DISubroutineType(types: !{})
!12 = !{i64 1898973705195084225, i64 1, !"H"}
!13 = distinct !DISubprogram(name: "H", file: !1, line: 33, type: !11, spFlags: DISPFlagDefinition, unit: !0)
!14 = !DILexicalBlockFile(scope: !13, file: !1, discriminator: 186646551)
!15 = distinct !DILocation(line: 34, scope: !14)
!16 = !DILocation(line: 22, column: 2, scope: !9, inlinedAt: !15)
