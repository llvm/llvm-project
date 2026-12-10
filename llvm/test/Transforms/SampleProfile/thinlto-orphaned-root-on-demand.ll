; The matcher and the profiled call graph both need their inputs before
; annotation. Without either consumer we should not load unreachable roots.
; R survives inside H, which itself has no standalone profile. When G inlines
; H, its nested H profile supplies the call-site evidence for recovering R.
; REQUIRES: asserts
; RUN: split-file %S/thinlto-orphaned-nonlocal-root.ll %t
; RUN: llvm-profdata merge --sample --extbinary %t/prof.txt -o %t/full.prof
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %t/prof.txt -o %t/full.md5
; RUN: sed -n '/^R:/,$p' %t/prof.txt | llvm-profdata merge --sample --extbinary - -o %t/only-r.prof
; DEFINE: %{post} = opt %t/post.ll -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline \
; DEFINE:   -sample-profile-preserve-orphaned-inlines -debug-only=sample-profile \
; DEFINE:   -pass-remarks=sample-profile-inline -disable-output
; DEFINE: %{static} = -use-profiled-call-graph=false
; DEFINE: %{no-match} = -salvage-stale-profile=false -salvage-unused-profile=false
; RUN: %{post} %{static} %{no-match} -sample-profile-file=%t/full.prof 2>&1 | FileCheck %s --check-prefix=LAZY
; RUN: %{post} %{static} %{no-match} -sample-profile-file=%t/full.md5 2>&1 | FileCheck %s --check-prefix=LAZY
; LAZY: 'H' inlined into 'G'
; LAZY: Loaded inline frame root: R
; LAZY: 'ext' inlined into 'G'
; RUN: %{post} %{static} %{no-match} -sample-profile-file=%t/only-r.prof 2>&1 | FileCheck %s --check-prefix=UNUSED --allow-empty
; UNUSED-NOT: Loaded inline frame root:
; RUN: %{post} %{static} -sample-profile-file=%t/only-r.prof 2>&1 | FileCheck %s --check-prefix=EARLY
; RUN: %{post} %{no-match} -sample-profile-file=%t/only-r.prof 2>&1 | FileCheck %s --check-prefix=EARLY
; EARLY: Loaded inline frame root: R
