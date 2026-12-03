; Root retrieval does not authorize reuse at every inline site. Use text
; profiles so every root is already loaded: these checks must exercise the
; annotation fallback, not the extbinary reader's selective-loading filter.
; All profiles and inline locations use pseudo-probes. Disable stale matching
; so it cannot repair the deliberately missing or conflicting call targets.
;
; Reuse the existing G -> R -> ext and G -> R -> S -> ext fixtures and metadata.
; RUN: split-file %S/thinlto-orphaned-local-root.ll %t
; RUN: split-file %s %t
; RUN: cat %t/common.ll >> %t/post.ll
; RUN: cat %t/common.ll >> %t/post-chain.ll
; RUN: cat %t/common.ll >> %t/post-partial.ll
; DEFINE: %{post} = opt -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -sample-profile-preserve-orphaned-inlines \
; DEFINE:   -salvage-stale-profile=false -salvage-unused-profile=false \
; DEFINE:   -pass-remarks=sample-profile-inline -o /dev/null
;
; A valid loaded root and callsite recover ext. Changing only G's callsite
; must reject recovery, even though R's complete root is still in memory.
; RUN: %{post} %t/post.ll -sample-profile-file=%t/prof.txt 2>&1 | FileCheck %s --check-prefix=ACCEPT
; RUN: sed 's/^ 2: 1000 R:1000$/ 2: 1000/' %t/prof.txt > %t/no-target.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/no-target.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; RUN: sed 's/^ 2: 1000 R:1000$/ 2: 1000 Q:1000/' %t/prof.txt > %t/wrong-target.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/wrong-target.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; RUN: sed '/^ 2: 1000 R:1000$/d' %t/prof.txt > %t/no-callsite.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/no-callsite.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; RUN: sed 's/^ 2: 1000 R:1000$/ 2: 1000 R:0/' %t/prof.txt > %t/zero-target.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/zero-target.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; A target count greater than the root head count is accepted; equality is
; not required by the conservative count gate.
; RUN: sed 's/^ 2: 1000 R:1000$/ 2: 2000 R:2000/' %t/prof.txt > %t/larger-target.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/larger-target.txt 2>&1 | FileCheck %s --check-prefix=ACCEPT
;
; S's root and its ext context exist in every chain case. If R cannot be
; recovered, annotation must stop at R instead of skipping directly to S.
; RUN: %{post} %t/post-chain.ll -sample-profile-file=%t/prof-chain.txt 2>&1 | FileCheck %s --check-prefix=ACCEPT
; RUN: sed '/^R:/,/^ !CFGChecksum: 2$/d' %t/prof-chain.txt > %t/chain-no-root.txt
; RUN: %{post} %t/post-chain.ll -sample-profile-file=%t/chain-no-root.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; RUN: sed 's/^R:2000:1000$/R:2000:2000/' %t/prof-chain.txt > %t/chain-partial-root.txt
; RUN: %{post} %t/post-chain.ll -sample-profile-file=%t/chain-partial-root.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; RUN: sed 's/^ !CFGChecksum: 2$/ !CFGChecksum: 9/' %t/prof-chain.txt > %t/chain-stale-root.txt
; RUN: %{post} %t/post-chain.ll -sample-profile-file=%t/chain-stale-root.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
;
; The nested R instance is valid. Its separate root has both a zero head
; count and a mismatched checksum. Root-fallback guards must not reject an
; already matched nested instance or replace it with the invalid root.
; RUN: sed -e 's/^R:2000:1000$/R:2000:0/' -e 's/^ !CFGChecksum: 2$/ !CFGChecksum: 9/' %t/prof-nested.txt > %t/nested-invalid-root.txt
; RUN: %{post} %t/post.ll -sample-profile-file=%t/nested-invalid-root.txt 2>&1 | FileCheck %s --check-prefix=ACCEPT
;
; Both inline copies name the SAME root R, unlike the shared-site R/Q test.
; Each site accounts for only 500 of R's 1000 entries. Neither site may reuse
; the full root. The positive control proves that both inline chains can be
; recovered when their target counts meet the gate.
; RUN: %{post} %t/post-partial.ll -sample-profile-file=%t/prof-partial.txt 2>&1 | FileCheck %s --check-prefix=REJECT --allow-empty
; RUN: sed 's/^ \([23]\): 500 R:500$/ \1: 1000 R:1000/' %t/prof-partial.txt > %t/prof-full-copies.txt
; RUN: %{post} %t/post-partial.ll -sample-profile-file=%t/prof-full-copies.txt 2>&1 | FileCheck %s --check-prefix=TWO-COPIES
;
; ACCEPT: 'ext' inlined into 'G' to match profiling context with (cost=always): preinliner
; REJECT-NOT: 'ext' inlined into 'G'
; TWO-COPIES-COUNT-2: 'ext' inlined into 'G' to match profiling context with (cost=always): preinliner
;
;--- prof-partial.txt
G:1500:500
 1: 500
 2: 500 R:500
 3: 500 R:500
 !CFGChecksum: 1
R:2000:1000
 1: 1000
 2: ext:1000
  1: 1000
  !CFGChecksum: 3
  !Attributes: 2
 !CFGChecksum: 2

;--- post-partial.ll
; Two sequential inline copies of R at different callsites in G. Each R's
; entry probe and ext call use the same frame, but the two frames are distinct.
source_filename = "a.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 !guid !14 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !15
  %r = call i64 @ext(i64 %n), !dbg !16
  call void @llvm.pseudoprobe(i64 9084449867242398177, i64 1, i32 0, i64 -1), !dbg !37
  %s = call i64 @ext(i64 %r), !dbg !38
  ret i64 %s
}

!llvm.pseudo_probe_desc = !{!3, !4, !17}

; Discriminator 186646559 encodes direct call probe 3 in G. All other
; metadata, including R's probe-2 callsite, comes from common.ll.
!35 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646559)
!36 = distinct !DILocation(line: 1, scope: !35)
!37 = !DILocation(line: 2, scope: !9, inlinedAt: !36)
!38 = distinct !DILocation(line: 2, scope: !12, inlinedAt: !36)
