; REQUIRES: asserts
; Check that in ThinLTO pre-link the sample profile reader also loads the
; profiles of top-level functions that contain an inlined instance of a
; function defined in the module, using the inline context roots section.
; bar is inlined into main (via foo) and baz, and has no profile of its own.
; The (inlinee, root) GUID pairs are also recorded in bar's entry count
; metadata, apart from the import GUIDs.

; RUN: llvm-profdata merge --sample --extbinary --gen-inline-context-roots %S/Inputs/inlinee-top-level.prof -o %t.afdo
; RUN: llvm-profdata merge --sample --extbinary --gen-inline-context-roots --use-md5 %S/Inputs/inlinee-top-level.prof -o %t.md5.afdo
; RUN: llvm-profdata merge --sample --extbinary %S/Inputs/inlinee-top-level.prof -o %t.nomap.afdo

; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -debug-only=samplepgo-reader -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.md5.afdo -debug-only=samplepgo-reader -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOAD-MD5

; Not loaded when disabled, outside ThinLTO pre-link, or without the section.
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -sample-profile-load-inlinee-top-level=0 -debug-only=samplepgo-reader -o /dev/null 2>&1 | FileCheck %s --allow-empty --check-prefix=NOLOAD
; RUN: opt < %s -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -debug-only=samplepgo-reader -o /dev/null 2>&1 | FileCheck %s --allow-empty --check-prefix=NOLOAD
; RUN: opt < %s -passes='default<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -debug-only=samplepgo-reader -o /dev/null 2>&1 | FileCheck %s --allow-empty --check-prefix=NOLOAD
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.nomap.afdo -debug-only=samplepgo-reader -o /dev/null 2>&1 | FileCheck %s --allow-empty --check-prefix=NOLOAD

; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -S | FileCheck %s --check-prefix=ROOTS
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.md5.afdo -S | FileCheck %s --check-prefix=ROOTS
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -sample-profile-load-inlinee-top-level=0 -S | FileCheck %s --check-prefix=NOROOTS
; RUN: opt < %s -passes='thinlto<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -S | FileCheck %s --check-prefix=NOROOTS
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.nomap.afdo -S | FileCheck %s --check-prefix=NOROOTS

; The pairs are not import GUIDs, so the summary has no call edges for them.
; RUN: opt < %s -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=%t.afdo -module-summary -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=SUMMARY

; Profiles are loaded in GUID order; qux contains no inlinee from this module.
; LOAD-NOT:  Load top-level profile of inlinee container: qux
; LOAD:      Load top-level profile of inlinee container: baz
; LOAD-NEXT: Load top-level profile of inlinee container: main
; LOAD-NOT:  Load top-level profile of inlinee container:

; MD5 GUIDs of baz and main.
; LOAD-MD5:      Load top-level profile of inlinee container: 7546896869197086323
; LOAD-MD5-NEXT: Load top-level profile of inlinee container: 15822663052811949562
; LOAD-MD5-NOT:  Load top-level profile of inlinee container:

; NOLOAD-NOT: Load top-level profile of inlinee container

; GUIDs of bar, baz and main, as signed integers, in GUID order of the roots.
; ROOTS: define void @bar() {{.*}}!prof ![[#PROF:]]
; ROOTS: ![[#PROF]] = !{!"function_entry_count", i64 -1, !"inline_context_roots", i64 -2012135647395072713, i64 7546896869197086323, i64 -2012135647395072713, i64 -2624081020897602054}

; NOROOTS-NOT: inline_context_roots

; A calls list would follow the function flags.
; SUMMARY: gv: (name: "bar", {{.*}}, insts: 1, funcFlags: ({{[^)]*}})))) ; guid = 16434608426314478903

define void @bar() #0 {
  ret void
}

attributes #0 = { "use-sample-profile" }
