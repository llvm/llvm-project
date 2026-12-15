; Recover a missing inline context from an eliminated function's separate
; profile root. Pre-link import-hint preservation is tested separately in
; thinlto-preserve-import-hints.ll.

; RUN: split-file %s %t
; RUN: cat %t/common.ll >> %t/post.ll
; RUN: cat %t/common.ll >> %t/post-chain.ll
; RUN: cat %t/common.ll >> %t/post-shared.ll
; RUN: cat %t/stale-r.ll %t/common.ll >> %t/post-stale.ll
; RUN: cat %t/post-stale-chain.ll %t/stale-r.ll %t/fresh-s.ll %t/common.ll > %t/stale-chain.ll
; RUN: cat %t/post-stale-chain.ll %t/stale-r.ll %t/stale-s.ll %t/common.ll > %t/two-stale.ll
; DEFINE: %{post} = opt -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -pass-remarks=sample-profile-inline -o /dev/null
; DEFINE: %{enable} = -sample-profile-preserve-orphaned-inlines
; DEFINE: %{merge} = llvm-profdata merge --sample --extbinary
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.txt -sample-profile-preserve-orphaned-inlines=false 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.txt 2>&1 | FileCheck %s --check-prefix=POST-ON

;; An imported optimization-only body is not a surviving emitted definition.
; RUN: cat %t/post.ll %t/imported-root.ll > %t/post-imported.ll
; RUN: %{post} %t/post-imported.ll -sample-profile-file=%t/prof.txt 2>&1 | FileCheck %s --check-prefix=POST-ON
; RUN: sed 's/define available_externally i64 @R/define i64 @R/' %t/post-imported.ll > %t/post-retained.ll
; RUN: %{post} %t/post-retained.ll -sample-profile-file=%t/prof.txt 2>&1 | FileCheck %s --check-prefix=POST-OFF --allow-empty

;; Post-link recovers non-local roots by default too. Disabling recovery
;; rejects them. Both local and non-local roots retain the call-count and
;; checksum checks.
; RUN: sed 's/DISPFlagLocalToUnit | //' %t/post.ll > %t/post-nonlocal.ll
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof.txt -sample-profile-preserve-orphaned-inlines=false 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: sed 's/^R:2000:1000$/R:2000:2000/' %t/prof.txt > %t/prof-multi.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-multi.txt %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
;; A zero head cannot prove exclusive ownership of the root's body samples.
; RUN: sed 's/^R:2000:1000$/R:2000:0/' %t/prof.txt > %t/prof-zero-head.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-zero-head.txt 2>&1 | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{merge} %t/prof-zero-head.txt -o %t/prof-zero-head.extbinary
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-zero-head.extbinary 2>&1 | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: sed 's/^ !CFGChecksum: 2$/ !CFGChecksum: 9/' %t/prof.txt > %t/prof-stale.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-stale.txt %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty

; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof.txt 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof-multi.txt 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof-stale.txt 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty

;; The same profiles in extbinary format. Its reader loads only the profiles of
;; functions in the module, so post-link must load R's profile explicitly. The
;; same gates apply.
; RUN: %{merge} %t/prof.txt -o %t/prof.extbinary
; RUN: %{merge} %t/prof-multi.txt -o %t/prof-multi.extbinary
; RUN: %{merge} %t/prof-stale.txt -o %t/prof-stale.extbinary
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.extbinary -sample-profile-preserve-orphaned-inlines=false 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof.extbinary 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof.extbinary -sample-profile-preserve-orphaned-inlines=false 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof-multi.extbinary 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post-nonlocal.ll -sample-profile-file=%t/prof-stale.extbinary 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-multi.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-stale.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
;; MD5 names, including the Eytzinger offset table layout.
; RUN: %{merge} --use-md5 %t/prof.txt -o %t/prof.md5
; RUN: %{merge} --use-md5 --md5-indexed-tables %t/prof.txt -o %t/prof.md5.eytzinger
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.md5 %{enable} 2>&1 | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.md5.eytzinger %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-ON

;; Post-link loads a root only when a nested lookup misses and the caller
;; records a call to it. With R's root loaded, R's frame misses S, so a second
;; round loads S's root.
; RUN: %{merge} %t/prof-chain.txt -o %t/prof-chain.extbinary
; RUN: %{post} %t/post-chain.ll -sample-profile-file=%t/prof-chain.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CHAIN
; RUN: %if asserts %{ %{post} %t/post-chain.ll -sample-profile-file=%t/prof-chain.extbinary %{enable} -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED2 %}
;; R and Q, two promoted targets of one call, share the inline site in G. Both
;; roots are loaded.
; RUN: %{merge} %t/prof-shared.txt -o %t/prof-shared.extbinary
; RUN: %{post} %t/post-shared.ll -sample-profile-file=%t/prof-shared.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SHARED
; RUN: %if asserts %{ %{post} %t/post-shared.ll -sample-profile-file=%t/prof-shared.extbinary %{enable} -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED2 %}
;; No root is loaded when G's profile already has R nested, when the profile
;; has no root for R, or (with stale matching disabled) when G's call site
;; does not record R. Matching can need the root even when callsites disagree.
; RUN: %{merge} %t/prof-nested.txt -o %t/prof-nested.extbinary
; RUN: sed '/^R:/,$d' %t/prof.txt | %{merge} - -o %t/prof-noroot.extbinary
; RUN: sed 's/^ 2: 1000 R:1000$/ 2: 1000/' %t/prof.txt | %{merge} - -o %t/prof-notarget.extbinary
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-nested.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-noroot.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof-notarget.extbinary %{enable} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %if asserts %{ %{post} %t/post.ll -sample-profile-file=%t/prof.extbinary %{enable} -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED1 %}
; RUN: %if asserts %{ %{post} %t/post.ll -sample-profile-file=%t/prof-nested.extbinary %{enable} -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED0 %}
; RUN: %if asserts %{ %{post} %t/post.ll -sample-profile-file=%t/prof-noroot.extbinary %{enable} -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED0 %}
; RUN: %if asserts %{ %{post} %t/post.ll -sample-profile-file=%t/prof-notarget.extbinary %{enable} -salvage-stale-profile=false -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED0 %}

;; With matching on, load R but do not reuse it: G did not record R as a target.
; RUN: %{post} %t/post-stale.ll -sample-profile-file=%t/prof-notarget.extbinary -salvage-stale-profile \
; RUN:   %if asserts %{ -stats %} > %t/notarget.log 2>&1
; RUN: FileCheck %s --check-prefix=POST-OFF --allow-empty < %t/notarget.log
; RUN: %if asserts %{ FileCheck %s --check-prefix=LOADED1 < %t/notarget.log %}
;; Matching alone does not enable orphan recovery or move it into pre-link.
; RUN: %if asserts %{ %{post} %t/post-stale.ll -sample-profile-file=%t/prof.extbinary -salvage-stale-profile \
; RUN:   -sample-profile-preserve-orphaned-inlines=false -stats 2>&1 | FileCheck %s --check-prefix=LOADED0 %}
; RUN: %if asserts %{ opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -disable-output \
; RUN:   %t/post-stale.ll -sample-profile-file=%t/prof.extbinary %{enable} -salvage-stale-profile -stats 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LOADED0 %}

;; R's ext call moves from profile probe 2 to IR probe 3.
; RUN: %{post} %t/post-stale.ll -sample-profile-file=%t/prof.txt -salvage-stale-profile=false 2>&1 | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/post-stale.ll -sample-profile-file=%t/prof.txt -salvage-stale-profile 2>&1 | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post-stale.ll -sample-profile-file=%t/prof.extbinary -salvage-stale-profile 2>&1 | FileCheck %s --check-prefix=POST-ON
; RUN: %{post} %t/post-stale.ll -sample-profile-file=%t/prof.md5 -salvage-stale-profile 2>&1 | FileCheck %s --check-prefix=POST-ON
;; Matching must collect R's anchors even when G has no root profile.
; RUN: sed -n '/^R:/,$p' %t/prof.txt | %{merge} - -o %t/inner-only.extbinary
; RUN: %if asserts %{ %{post} %t/post-stale.ll -sample-profile-file=%t/inner-only.extbinary -salvage-stale-profile -debug-only=sample-profile-matcher 2>&1 | FileCheck %s --check-prefix=INNER %}
; INNER: Run stale profile matching for R
; INNER: Callsite with callee:ext is matched from 3 to 2

;; In G -> R -> S -> ext, only R's call to S moves. Match that middle frame
;; before using S's root to inline ext.
; RUN: %{post} %t/stale-chain.ll -sample-profile-file=%t/prof-chain.extbinary -salvage-stale-profile=false 2>&1 \
; RUN:   | FileCheck %s --check-prefix=POST-OFF --allow-empty
; RUN: %{post} %t/stale-chain.ll -sample-profile-file=%t/prof-chain.extbinary -salvage-stale-profile \
; RUN:   %if asserts %{ -debug-only=sample-profile-matcher %} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CHAIN %if asserts %{ --check-prefix=MIDDLE %}
; MIDDLE: Run stale profile matching for R
; MIDDLE-NOT: Run stale profile matching for
; MIDDLE: Callsite with callee:S is matched from 3 to 2

;; In an MD5 profile, R and S have no surviving IR symbols. Match R before
;; its inlinee S: IR probe 3 in R and IR probe 4 in S both map to profile probe 2.
; RUN: %{merge} --use-md5 %t/prof-chain.txt -o %t/prof-chain.md5
; RUN: %{post} %t/two-stale.ll -sample-profile-file=%t/prof-chain.md5 -salvage-stale-profile \
; RUN:   %if asserts %{ -debug-only=sample-profile-matcher %} 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CHAIN %if asserts %{ --check-prefix=TWO %}
; TWO: Callsite with callee:S is matched from 3 to 2
; TWO: Callsite with callee:ext is matched from 4 to 2

;; G -> Q -> R -> S puts R at depth 2 and S at depth 3. A later probe in
;; G -> S -> R puts S at depth 1 and R still at depth 2. Match S first.
; RUN: %if asserts %{ cat %t/post-min-depth.ll %t/stale-r.ll %t/stale-s.ll %t/common.ll | \
; RUN:   %{post} - -sample-profile-file=%t/prof-chain.txt -salvage-stale-profile -debug-only=sample-profile-matcher 2>&1 \
; RUN:   | FileCheck %s --check-prefix=MIN-DEPTH %}
; MIN-DEPTH: Callsite with callee:ext is matched from 4 to 2
; MIN-DEPTH: Callsite with callee:S is matched from 3 to 2

; POST-OFF-NOT: 'ext' inlined into 'G'
; POST-ON: remark: a.c:2:0: 'ext' inlined into 'G' to match profiling context with (cost=always): preinliner
; CHAIN: remark: a.c:4:0: 'ext' inlined into 'G' to match profiling context with (cost=always): preinliner
; SHARED-DAG: remark: a.c:2:0: 'ext' inlined into 'G' {{.*}}preinliner
; SHARED-DAG: remark: a.c:5:0: 'ext2' inlined into 'G' {{.*}}preinliner
; LOADED2: 2 sample-profile - Number of orphaned root profiles loaded on demand
; LOADED1: 1 sample-profile - Number of orphaned root profiles loaded on demand
; LOADED0-NOT: orphaned root profiles

;--- prof.txt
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

;--- prof-nested.txt
G:2000:1000
 1: 1000
 2: R:1000
  1: 1000
  2: ext:1000
   1: 1000
   !CFGChecksum: 3
   !Attributes: 2
  !CFGChecksum: 2
 !CFGChecksum: 1
R:2000:1000
 1: 1000
 !CFGChecksum: 2

;--- prof-chain.txt
G:2000:1000
 1: 1000
 2: 1000 R:1000
 !CFGChecksum: 1
R:2000:1000
 1: 1000
 2: 1000 S:1000
 !CFGChecksum: 2
S:2000:1000
 1: 1000
 2: ext:1000
  1: 1000
  !CFGChecksum: 3
  !Attributes: 2
 !CFGChecksum: 4

;--- prof-shared.txt
G:2000:1000
 1: 1000
 2: 1000 Q:500 R:500
 !CFGChecksum: 1
R:1000:500
 1: 500
 2: ext:500
  1: 500
  !CFGChecksum: 3
  !Attributes: 2
 !CFGChecksum: 2
Q:1000:500
 1: 500
 2: ext2:500
  1: 500
  !CFGChecksum: 6
  !Attributes: 2
 !CFGChecksum: 5

;--- post.ll
;; pre.ll after pre-link with R inlined into G, and ext imported.
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  %r = call i64 @ext(i64 %n), !dbg !16
  ret i64 %r
}

!llvm.pseudo_probe_desc = !{!3, !4, !17}

;--- post-chain.ll
;; G with local R and S inlined: G -> R -> S -> ext.
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  call void @llvm.pseudoprobe(i64 551554382388837469, i64 1, i32 0, i64 -1), !dbg !22
  %r = call i64 @ext(i64 %n), !dbg !23
  ret i64 %r
}

!llvm.pseudo_probe_desc = !{!3, !4, !17, !24}

;--- post-shared.ll
;; G with local R and Q inlined at the same site (!7).
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  %r = call i64 @ext(i64 %n), !dbg !16
  call void @llvm.pseudoprobe(i64 974280323357775344, i64 1, i32 0, i64 -1), !dbg !27
  %q = call i64 @ext2(i64 %r), !dbg !29
  ret i64 %q
}

define available_externally i64 @ext2(i64 %n) #0 !dbg !31 !guid !32 {
  call void @llvm.pseudoprobe(i64 3613183346563194775, i64 1, i32 0, i64 -1), !dbg !34
  ret i64 %n
}

!llvm.pseudo_probe_desc = !{!3, !4, !17, !30, !33}

;--- common.ll
define available_externally i64 @ext(i64 %n) #0 !dbg !18 !guid !19 {
  call void @llvm.pseudoprobe(i64 -2953423517159131221, i64 1, i32 0, i64 -1), !dbg !20
  ret i64 %n
}

;; Shared debug metadata; each body keeps its own probe descriptor list.
declare void @llvm.pseudoprobe(i64, i64, i32, i64)

attributes #0 = { "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "a.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i64 -6455552227143004193, i64 1, !"G"}
!4 = !{i64 9084449867242398177, i64 2, !"R"}
!5 = distinct !DISubprogram(name: "G", file: !1, line: 1, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DILocation(line: 1, scope: !5)
!7 = distinct !DILocation(line: 1, scope: !8)
;; Discriminator 186646551 encodes direct call probe 2.
!8 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646551)
!9 = distinct !DISubprogram(name: "R", file: !1, line: 2, type: !13, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0)
!10 = !DILocation(line: 2, scope: !9)
!11 = !DILocation(line: 2, scope: !12)
!12 = !DILexicalBlockFile(scope: !9, file: !1, discriminator: 186646551)
!13 = !DISubroutineType(types: !{})
!14 = !{i64 -6455552227143004193}
!15 = !DILocation(line: 2, scope: !9, inlinedAt: !7)
!16 = distinct !DILocation(line: 2, scope: !12, inlinedAt: !7)
!17 = !{i64 -2953423517159131221, i64 3, !"ext"}
!18 = distinct !DISubprogram(name: "ext", file: !1, line: 3, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!19 = !{i64 -2953423517159131221}
!20 = !DILocation(line: 3, scope: !18)
!21 = distinct !DISubprogram(name: "S", file: !1, line: 4, type: !13, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0)
!22 = !DILocation(line: 4, scope: !21, inlinedAt: !16)
!23 = !DILocation(line: 4, scope: !25, inlinedAt: !16)
!24 = !{i64 551554382388837469, i64 4, !"S"}
!25 = !DILexicalBlockFile(scope: !21, file: !1, discriminator: 186646551)
!26 = distinct !DISubprogram(name: "Q", file: !1, line: 5, type: !13, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0)
!27 = !DILocation(line: 5, scope: !26, inlinedAt: !7)
!28 = !DILexicalBlockFile(scope: !26, file: !1, discriminator: 186646551)
!29 = !DILocation(line: 5, scope: !28, inlinedAt: !7)
!30 = !{i64 974280323357775344, i64 5, !"Q"}
!31 = distinct !DISubprogram(name: "ext2", file: !1, line: 6, type: !13, spFlags: DISPFlagDefinition, unit: !0)
!32 = !{i64 3613183346563194775}
!33 = !{i64 3613183346563194775, i64 6, !"ext2"}
!34 = !DILocation(line: 6, scope: !31)

;--- imported-root.ll
define available_externally i64 @R(i64 %n) #0 !dbg !9 {
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !10
  %r = call i64 @ext(i64 %n), !dbg !11
  ret i64 %r
}

;--- post-stale.ll
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  %r = call i64 @ext(i64 %n), !dbg !37
  ret i64 %r
}

!llvm.pseudo_probe_desc = !{!3, !35, !17}

;--- stale-r.ll
;; R's checksum changes and its direct call (ext or S) moves from probe 2 to 3.
!35 = !{i64 9084449867242398177, i64 9, !"R"}
!36 = !DILexicalBlockFile(scope: !9, file: !1, discriminator: 186646559)
!37 = distinct !DILocation(line: 2, scope: !36, inlinedAt: !7)

;--- post-stale-chain.ll
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  call void @llvm.pseudoprobe(i64 551554382388837469, i64 1, i32 0, i64 -1), !dbg !38
  %r = call i64 @ext(i64 %n), !dbg !39
  ret i64 %r
}

!38 = !DILocation(line: 4, scope: !21, inlinedAt: !37)

;--- fresh-s.ll
!llvm.pseudo_probe_desc = !{!3, !35, !17, !24}
!39 = !DILocation(line: 4, scope: !25, inlinedAt: !37)

;--- stale-s.ll
;; S's ext call also moves, from probe 2 to 4.
!llvm.pseudo_probe_desc = !{!3, !35, !17, !40}
!39 = !DILocation(line: 4, scope: !41, inlinedAt: !37)
!40 = !{i64 551554382388837469, i64 10, !"S"}
!41 = !DILexicalBlockFile(scope: !21, file: !1, discriminator: 186646567)

;--- post-min-depth.ll
define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  %r = call i64 @ext(i64 %n), !dbg !43
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !45
  ret i64 %r
}

!llvm.pseudo_probe_desc = !{!30}
!42 = distinct !DILocation(line: 2, scope: !36, inlinedAt: !29)
!43 = !DILocation(line: 4, scope: !41, inlinedAt: !42)
!44 = distinct !DILocation(line: 4, scope: !25, inlinedAt: !7)
!45 = !DILocation(line: 2, scope: !9, inlinedAt: !44)
