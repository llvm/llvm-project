; REQUIRES: aarch64-registered-target

; The summary of a callee in another module is not used if the function may be
; replaced for another reason than its linkage: noipa functions. No parameter
; accesses are recorded in the summary of those. nobuiltin functions are used
; like any other (unlike what hasExactDefinition would do, which we intentionally
; do not use). For semantic interposition see
; ipa-callee-semantic-interposition-lto2.ll.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary -stack-safety-run %t/caller.ll -o %t/caller.bc
; RUN: opt -module-summary -stack-safety-run %t/callee.ll -o %t/callee.bc
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallNoIPA,px \
; RUN:  -r %t/caller.bc,_CallNoIPALocal,px \
; RUN:  -r %t/caller.bc,_CallNoBuiltin,px \
; RUN:  -r %t/caller.bc,_CallNoBuiltinLocal,px \
; RUN:  -r %t/caller.bc,_NoIPA, \
; RUN:  -r %t/caller.bc,_NoIPALocal, \
; RUN:  -r %t/caller.bc,_NoBuiltin, \
; RUN:  -r %t/caller.bc,_NoBuiltinLocal, \
; RUN:  -r %t/callee.bc,_NoIPA,px \
; RUN:  -r %t/callee.bc,_NoIPALocal,px \
; RUN:  -r %t/callee.bc,_NoBuiltin,px \
; RUN:  -r %t/callee.bc,_NoBuiltinLocal,px \
; RUN:    2>&1 | FileCheck %s

;--- caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @NoIPA(ptr)
declare void @NoIPALocal(ptr)
declare void @NoBuiltin(ptr)
declare void @NoBuiltinLocal(ptr)

; Not used, as the function is noipa.
define void @CallNoIPA() {
; CHECK-LABEL: @CallNoIPA dso_preemptable{{$}}
; CHECK: [1]: full-set, @NoIPA(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoIPA(ptr %x)
  ret void
}

; Not used, as the function is noipa.
define void @CallNoIPALocal() {
; CHECK-LABEL: @CallNoIPALocal dso_preemptable{{$}}
; CHECK: [1]: full-set, @NoIPALocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoIPALocal(ptr %x)
  ret void
}

; Used, even though the function is nobuiltin: that is intentionally not looked at
; (see isEligibleCallee).
define void @CallNoBuiltin() {
; CHECK-LABEL: @CallNoBuiltin dso_preemptable{{$}}
; CHECK: [1]: [0,1), @NoBuiltin(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoBuiltin(ptr %x)
  ret void
}

; Used, as the definition is dso_local, although the function is nobuiltin.
define void @CallNoBuiltinLocal() {
; CHECK-LABEL: @CallNoBuiltinLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @NoBuiltinLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoBuiltinLocal(ptr %x)
  ret void
}

;--- callee.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define void @NoIPA(ptr %p) noipa {
  store i8 0, ptr %p
  ret void
}

define dso_local void @NoIPALocal(ptr %p) noipa {
  store i8 0, ptr %p
  ret void
}

define void @NoBuiltin(ptr %p) nobuiltin {
  store i8 0, ptr %p
  ret void
}

define dso_local void @NoBuiltinLocal(ptr %p) nobuiltin {
  store i8 0, ptr %p
  ret void
}
