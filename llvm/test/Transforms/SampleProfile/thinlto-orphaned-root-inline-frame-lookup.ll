; Discovery and annotation must look up the same inlinee. One suffix-elision
; step turns R.llvm.1.llvm.2 into R.llvm.1, not R. The nested profile for R
; at the same call site must not hide the separate root for R.llvm.1.
;
; RUN: split-file %S/thinlto-orphaned-local-root.ll %t
; RUN: split-file %s %t
; RUN: cat %t/post.ll %t/common.ll | sed -e 's/name: "R"/name: "R", linkageName: "R.llvm.1.llvm.2"/' -e 's/9084449867242398177/-8392684891269625537/g' -e 's/!"R"/!"R.llvm.1"/' > %t/input.ll
; RUN: llvm-profdata merge --sample --extbinary %t/suffix.txt -o %t/names.prof
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %t/suffix.txt -o %t/md5.prof
; DEFINE: %{post} = opt %t/input.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -sample-profile-preserve-orphaned-inlines -salvage-stale-profile=false \
; DEFINE:   -salvage-unused-profile=false -pass-remarks=sample-profile-inline -disable-output
; RUN: %{post} -sample-profile-file=%t/names.prof 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/md5.prof 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/names.prof -use-profiled-call-graph=false 2>&1 | FileCheck %s
; RUN: %{post} -sample-profile-file=%t/md5.prof -use-profiled-call-graph=false 2>&1 | FileCheck %s
; CHECK: 'ext' inlined into 'G' to match profiling context
;
;--- suffix.txt
G:3000:1000
 1: 1000
 2: 1000 R.llvm.1:1000
 2: R:1000
  1: 1000
  !CFGChecksum: 3
 !CFGChecksum: 1
R.llvm.1:2000:1000
 1: 1000
 2: ext:1000
  1: 1000
  !CFGChecksum: 3
  !Attributes: 2
 !CFGChecksum: 2
