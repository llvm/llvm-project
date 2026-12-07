;; Discovery must accept either kind of probe independently. It must ignore
;; non-probe instructions, including intrinsics with a probe discriminator.
;; The same inline frame has no other instruction that could mask a failure.
;; Also check that an ordinary root-frame probe remains harmless.
; REQUIRES: asserts
; RUN: rm -rf %t && split-file %s %t
; RUN: llvm-profdata merge --sample --extbinary %t/profile.txt -o %t/profile.extbinary
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %t/profile.txt -o %t/profile.md5
; RUN: opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.extbinary -salvage-stale-profile=false -salvage-unused-profile=false -debug-only=sample-profile -disable-output 2>&1 | FileCheck %s
; RUN: opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.md5 -salvage-stale-profile=false -salvage-unused-profile=false -debug-only=sample-profile -disable-output 2>&1 | FileCheck %s
; CHECK-DAG: Loaded inline frame root: block
; CHECK-DAG: Loaded inline frame root: callsite
; CHECK-NOT: Loaded inline frame root:
;; The negative roots have unique names. Match the entire output independently
;; of the order of the two positive messages.
; RUN: opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.extbinary -salvage-stale-profile=false -salvage-unused-profile=false -debug-only=sample-profile -disable-output 2>&1 | FileCheck %s --check-prefix=NEG --allow-empty
; RUN: opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.md5 -salvage-stale-profile=false -salvage-unused-profile=false -debug-only=sample-profile -disable-output 2>&1 | FileCheck %s --check-prefix=NEG --allow-empty
;; Verify that the negative witnesses reach the loader, including the no-DIL
;; call, which tests the null guard rather than a named inline frame.
; RUN: opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.extbinary -salvage-stale-profile=false -salvage-unused-profile=false -print-before=sample-profile -disable-output 2>&1 | FileCheck %s --check-prefix=PRESENT
; PRESENT-LABEL: IR Dump Before SampleProfileLoaderPass
; PRESENT: %b = call i64 @external(i64 %a), !dbg
; PRESENT-NEXT: %c = call i64 @llvm.bswap.i64(i64 %b), !dbg
; PRESENT-NEXT: %d = add i64 %c, 1, !dbg
; PRESENT-NEXT: %e = call i64 @external(i64 %d){{$}}
; NEG-NOT: Loaded inline frame root: ordinary
; NEG-NOT: Loaded inline frame root: intrinsic
; NEG-NOT: Loaded inline frame root: arithmetic

;--- profile.txt
G:600:100
 1: 100
 2: 100 block:100 callsite:100 ordinary:100 intrinsic:100 arithmetic:100
 !CFGChecksum: 1
block:100:100
 1: 100
 !CFGChecksum: 2
callsite:100:100
 1: 100
 !CFGChecksum: 2
ordinary:100:100
 1: 100
 !CFGChecksum: 2
intrinsic:100:100
 1: 100
 !CFGChecksum: 2
arithmetic:100:100
 1: 100
 !CFGChecksum: 2

;--- input.ll
source_filename = "probe-filter.c"
target triple = "x86_64-unknown-linux-gnu"

define i64 @G(i64 %n) #0 !dbg !5 {
  call void @llvm.pseudoprobe(i64 -6455552227143004193, i64 1, i32 0, i64 -1), !dbg !6
  call void @llvm.pseudoprobe(i64 965288012166418708, i64 1, i32 0, i64 0), !dbg !20
  %a = call i64 @external(i64 %n), !dbg !21
  %b = call i64 @external(i64 %a), !dbg !22
  %c = call i64 @llvm.bswap.i64(i64 %b), !dbg !23
  %d = add i64 %c, 1, !dbg !24
  %e = call i64 @external(i64 %d)
  ret i64 %e
}
declare i64 @external(i64)
declare i64 @llvm.bswap.i64(i64)
declare void @llvm.pseudoprobe(i64, i64, i32, i64)
attributes #0 = { "use-sample-profile" }
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!llvm.pseudo_probe_desc = !{!3, !25}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "probe-filter.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i64 -6455552227143004193, i64 1, !"G"}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "G", file: !1, line: 1, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DILocation(line: 1, scope: !5)
!7 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646551)
!8 = distinct !DILocation(line: 1, scope: !7)
!9 = distinct !DISubprogram(name: "block", file: !1, line: 2, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!10 = distinct !DISubprogram(name: "callsite", file: !1, line: 3, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!11 = distinct !DISubprogram(name: "ordinary", file: !1, line: 4, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!12 = distinct !DISubprogram(name: "intrinsic", file: !1, line: 5, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!13 = distinct !DISubprogram(name: "arithmetic", file: !1, line: 6, type: !4, spFlags: DISPFlagDefinition, unit: !0)
!14 = !DILexicalBlockFile(scope: !10, file: !1, discriminator: 186646551)
!15 = !DILexicalBlockFile(scope: !12, file: !1, discriminator: 186646551)
!16 = !DILexicalBlockFile(scope: !13, file: !1, discriminator: 186646551)
!20 = !DILocation(line: 2, scope: !9, inlinedAt: !8)
!21 = !DILocation(line: 3, scope: !14, inlinedAt: !8)
!22 = !DILocation(line: 4, scope: !11, inlinedAt: !8)
!23 = !DILocation(line: 5, scope: !15, inlinedAt: !8)
!24 = !DILocation(line: 6, scope: !16, inlinedAt: !8)
!25 = !{i64 965288012166418708, i64 2, !"block"}
