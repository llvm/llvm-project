; The matcher must see the separate root R before it aligns G's probes. R has
; no IR function. H has an inline frame for R, and its site count covers R's
; head count. The standalone G profile has block counts but no call targets.
; Only R's nested G profile records sink at old call probe 6. The IR calls
; sink at probe 5. The match also moves IR block probe 3 to old probe 4.
; G's left and right successors therefore receive weights 1 and 99.
;
; RUN: split-file %s %t
; RUN: llvm-profdata merge --sample --extbinary %t/prof.txt -o %t/probe.prof
; DEFINE: %{post} = opt %t/post.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline
; RUN: %{post} -sample-profile-file=%t/probe.prof -S | FileCheck %s --check-prefix=PRELOAD
;
; Keep recovery enabled. Change only the target inside R -> G, and keep its
; sample count. Now G has no matching sink anchor. Old probe 4 coincides
; with the current left call probe. G's branch weights are reversed.
; RUN: sed 's/sink:100/other:100/' %t/prof.txt | llvm-profdata merge --sample --extbinary - -o %t/no-anchor.prof
; RUN: %{post} -sample-profile-file=%t/no-anchor.prof -S | FileCheck %s --check-prefix=NOANCHOR
;
; A site count of 1000 does not cover a root head count of 1001. The loader
; must reject root reuse at H, but the matcher must still see R's anchor.
; RUN: sed 's/^R:1100:1000$/R:1100:1001/' %t/prof.txt | llvm-profdata merge --sample --extbinary - -o %t/reject.prof
; RUN: %{post} -sample-profile-file=%t/reject.prof -S | FileCheck %s --check-prefix=PRELOAD
;
; PRELOAD-LABEL: define {{.*}}@G(
; PRELOAD: br i1 %c, label %left, label %right, {{.*}}!prof ![[W:[0-9]+]]
; PRELOAD: ![[W]] = !{!"branch_weights", i32 1, i32 99}
; NOANCHOR-LABEL: define {{.*}}@G(
; NOANCHOR: br i1 %c, label %left, label %right, {{.*}}!prof ![[W:[0-9]+]]
; NOANCHOR: ![[W]] = !{!"branch_weights", i32 99, i32 1}

;--- prof.txt
G:200:100
 1: 100
 2: 1
 4: 99
 !CFGChecksum: 222
H:2000:1000
 1: 1000
 2: 1000 R:1000
 !CFGChecksum: 101
R:1100:1000
 1: 1000
 2: G:100
  6: 100 sink:100
  !CFGChecksum: 222
 !CFGChecksum: 303

;--- post.ll
; Post-link IR. H contains an inline frame for R; no definition or declaration of R exists.
; G is a separate function. Only R's nested G profile records G's call to sink.
source_filename = "order.c"
target triple = "x86_64-unknown-linux-gnu"

define i32 @G(i1 %c) #0 !dbg !5 {
entry:
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  br i1 %c, label %left, label %right, !dbg !6
left:
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 2, i32 0, i64 -1), !dbg !6
  %l = call i32 @cold_work(), !dbg !27
  ret i32 %l
right:
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 3, i32 0, i64 -1), !dbg !6
  %r = call i32 @sink(), !dbg !7
  ret i32 %r
}

define i32 @H() #0 !dbg !21 {
  call void @llvm.pseudoprobe(i64 1898973705195084225, i64 1, i32 0, i64 -1), !dbg !23
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  ret i32 0
}

declare i32 @sink()
declare i32 @cold_work()
declare void @llvm.pseudoprobe(i64, i64, i32, i64)
attributes #0 = { noinline "use-sample-profile" }
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!llvm.pseudo_probe_desc = !{!3, !22}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "order.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i64 -6455552227143004193, i64 111, !"G"}
!5 = distinct !DISubprogram(name: "G", file: !1, line: 1, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DILocation(line: 1, scope: !5)
; IR call probe 5 for sink, IR call probe 4 for cold_work.
!7 = !DILocation(line: 2, scope: !8)
!8 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646575)
!26 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646567)
!27 = !DILocation(line: 3, scope: !26)
!9 = distinct !DISubprogram(name: "R", file: !1, line: 10, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!13 = !DISubroutineType(types: !{})
!15 = !DILocation(line: 10, scope: !9, inlinedAt: !24)
!21 = distinct !DISubprogram(name: "H", file: !1, line: 20, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!22 = !{i64 1898973705195084225, i64 101, !"H"}
!23 = !DILocation(line: 20, scope: !21)
!24 = distinct !DILocation(line: 21, scope: !25)
!25 = !DILexicalBlockFile(scope: !21, file: !1, discriminator: 186646551)
