; A ThinLTO promotion suffix belongs to the IR linkage name, not the profile.
; The inline frame names R.llvm.12345, but both the target in G and the
; separate root use R. The probe GUID is also the original GUID for R.
;
; RUN: split-file %S/thinlto-orphaned-local-root.ll %t
; RUN: cat %t/post.ll %t/common.ll | sed 's/name: "R"/name: "R", linkageName: "R.llvm.12345"/' > %t/input.ll
; DEFINE: %{post} = opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -salvage-stale-profile=false -salvage-unused-profile=false -pass-remarks=sample-profile-inline -disable-output
;
; First require standalone-root recovery, with both eager and late reads.
; RUN: llvm-profdata merge --sample --extbinary %t/prof.txt -o %t/names.prof
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %t/prof.txt -o %t/md5.prof
; RUN: %{post} -sample-profile-file=%t/names.prof 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/md5.prof 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/names.prof -use-profiled-call-graph=false 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/md5.prof -use-profiled-call-graph=false 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/names.prof -sample-profile-preserve-orphaned-inlines=false 2>&1 | FileCheck %s --check-prefix=NO-ROOT --allow-empty
;
; When G already has a nested R, the same IR must work even with recovery off.
; RUN: llvm-profdata merge --sample --extbinary %t/prof-nested.txt -o %t/nested.prof
; RUN: %{post} -sample-profile-file=%t/nested.prof -sample-profile-preserve-orphaned-inlines=false 2>&1 | FileCheck %s
;
; CHECK: 'ext' inlined into 'G' to match profiling context
; NO-ROOT-NOT: 'ext' inlined into 'G'
