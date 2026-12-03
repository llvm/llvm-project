; Preserve hints through actual pre-link inlining without changing entry counts.
; Multiple callers, retained bodies, and both writers are covered by
; Transforms/Inline/sample-import-hints.ll.
;
; RUN: split-file %s %t
; DEFINE: %{pre} = opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -sample-profile-file=%t/profile.txt -S
; DEFINE: %{check} = FileCheck %s --check-prefix=ON
; RUN: %{pre} %t/input.ll -sample-profile-preserve-import-hints=false -o %t/off.ll
; RUN: FileCheck %s --check-prefix=OFF -DCOUNT=1000 < %t/off.ll
; RUN: %{pre} %t/input.ll -o %t/pre.ll
; RUN: %{check} -DCOUNT=1000 --check-prefix=DELETED < %t/pre.ll
; RUN: %{pre} %t/input.ll -sample-profile-preserve-import-hints=true -o %t/on.ll
; RUN: diff %t/pre.ll %t/on.ll
; Both summary writers retain MD_prof and recognize the inherited critical edge.
; RUN: opt -module-summary %t/pre.ll -o %t/summary.bc
; RUN: llvm-dis %t/summary.bc -o - | FileCheck %s --check-prefixes=ON,SUMMARY -DCOUNT=1000 --implicit-check-not=sample.pending.imports
; RUN: opt -thinlto-bc %t/pre.ll -o %t/thin.bc
; RUN: llvm-dis %t/thin.bc -o - | FileCheck %s --check-prefixes=ON,SUMMARY -DCOUNT=1000 --implicit-check-not=sample.pending.imports
; Disabled propagation leaves only the ordinary call edge, not a critical edge.
; RUN: opt -module-summary %t/off.ll -o %t/off.bc
; RUN: llvm-dis %t/off.bc -o - | FileCheck %s --check-prefix=DISABLED-SUMMARY --implicit-check-not='hotness: critical'
; RUN: opt -module-summary -force-summary-edges-cold=all %t/pre.ll -o %t/cold.bc
; RUN: llvm-dis %t/cold.bc -o - | FileCheck %s --check-prefix=COLD-SUMMARY --implicit-check-not='hotness: critical'
; The same behavior for a non-local, discardable definition and extbinary/MD5.
; RUN: sed -e 's/define internal/define linkonce_odr/' -e 's/DISPFlagLocalToUnit | //' -e 's/#0 !dbg !9/alwaysinline #0 !dbg !9/' %t/input.ll > %t/nonlocal.ll
; RUN: %{pre} %t/nonlocal.ll | %{check} -DCOUNT=1000 --check-prefix=DELETED
; RUN: llvm-profdata merge --sample --extbinary %t/profile.txt -o %t/profile.extbinary
; RUN: llvm-profdata show --sample --show-sec-info-only %t/profile.extbinary | FileCheck %s --check-prefix=PROBE
; RUN: %{pre} %t/input.ll -sample-profile-file=%t/profile.extbinary | %{check} -DCOUNT=1000 --check-prefix=DELETED
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %t/profile.txt -o %t/profile.md5
; RUN: %{pre} %t/input.ll -sample-profile-file=%t/profile.md5 | %{check} -DCOUNT=1000 --check-prefix=DELETED
; Remove G's profile: its entry count stays unknown in both linkage cases.
; RUN: sed -n '/^R:/,$p' %t/profile.txt > %t/no-caller-profile.txt
; RUN: %{pre} %t/input.ll -sample-profile-file=%t/no-caller-profile.txt -sample-profile-preserve-import-hints=false | FileCheck %s --check-prefix=OFF -DCOUNT=-1
; RUN: %{pre} %t/input.ll -sample-profile-file=%t/no-caller-profile.txt | %{check} -DCOUNT=-1
; RUN: %{pre} %t/nonlocal.ll -sample-profile-file=%t/no-caller-profile.txt | %{check} -DCOUNT=-1
; A surviving R keeps its own hint while its inline copy in G receives it too.
; RUN: sed -e 's/define internal/define/' -e 's/DISPFlagLocalToUnit | //' -e 's/#0 !dbg !9/alwaysinline #0 !dbg !9/' %t/input.ll > %t/retained.ll
; RUN: %{pre} %t/retained.ll | FileCheck %s --check-prefix=RETAINED
; Non-LTO and post-link sample annotation do not create import GUID lists.
; RUN: opt -passes='default<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.txt -S %t/input.ll | FileCheck %s --check-prefix=OFF -DCOUNT=1000
; RUN: opt -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -sample-profile-file=%t/profile.txt -S %t/input.ll | FileCheck %s --check-prefix=OFF -DCOUNT=1000
; The sample loader itself may inline an already annotated R. Its later entry
; count annotation must not discard the GUIDs inherited by G.
; Seed R's import list explicitly: the default loader visits G before R.
; RUN: sed 's/#0 !dbg !9 {/#0 !dbg !9 !prof !14 {/' %t/input.ll > %t/loader-input.ll
; RUN: cat %t/initial-imports.ll >> %t/loader-input.ll
; RUN: %{pre} %t/loader-input.ll -sample-profile-file=%t/loader-inline.txt | %{check} -DCOUNT=2000 --check-prefix=DELETED
;
; ON: define {{.*}} @G({{.*}} !prof ![[#G:]]
; OFF: define {{.*}} @G({{.*}} !prof ![[#G:]]
; DELETED-NOT: define {{.*}} @R(
; ON: ![[#G]] = !{!"function_entry_count", i64 [[COUNT]], i64 -2953423517159131221}
; OFF: ![[#G]] = !{!"function_entry_count", i64 [[COUNT]]}
; SUMMARY-DAG: ^[[EXT:[0-9]+]] = gv: (name: "ext")
; SUMMARY-DAG: name: "G", {{.*}}calls: ((callee: ^[[EXT]], hotness: critical, tail: 1))
; DISABLED-SUMMARY-DAG: ^[[EXT:[0-9]+]] = gv: (name: "ext")
; DISABLED-SUMMARY-DAG: name: "G", {{.*}}calls: ((callee: ^[[EXT]], hotness: hot, tail: 1))
; COLD-SUMMARY-DAG: ^[[EXT:[0-9]+]] = gv: (name: "ext")
; COLD-SUMMARY-DAG: name: "G", {{.*}}calls: ((callee: ^[[EXT]], hotness: cold, tail: 1))
; PROBE: FunctionMetadata - {{.*}}Flags: {probe,attr}
; RETAINED: define {{.*}} @G({{.*}} !prof ![[G:[0-9]+]]
; RETAINED: define {{.*}} @R({{.*}} !prof ![[R:[0-9]+]]
; RETAINED: ![[G]] = !{!"function_entry_count", i64 1000, i64 -2953423517159131221}
; RETAINED: ![[R]] = !{!"function_entry_count", i64 {{[0-9]+}}, i64 -2953423517159131221}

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

;--- loader-inline.txt
G:6000:2000
 1: 2000
 2: R:2000
  1: 2000
  !CFGChecksum: 2
  !Attributes: 2
 !CFGChecksum: 1
R:2000:1000
 1: 1000
 2: ext:1000
  1: 1000
  !CFGChecksum: 3
  !Attributes: 2
 !CFGChecksum: 2

;--- initial-imports.ll
!14 = !{!"function_entry_count", i64 1000, i64 -2953423517159131221}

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
; Discriminator 186646551 encodes direct call probe 2.
!8 = !DILexicalBlockFile(scope: !5, file: !1, discriminator: 186646551)
!9 = distinct !DISubprogram(name: "R", file: !1, line: 2, type: !13, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0)
!10 = !DILocation(line: 2, scope: !9)
!11 = !DILocation(line: 2, scope: !12)
!12 = !DILexicalBlockFile(scope: !9, file: !1, discriminator: 186646551)
!13 = !DISubroutineType(types: !{})
