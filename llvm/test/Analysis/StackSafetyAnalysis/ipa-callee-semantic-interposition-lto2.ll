; REQUIRES: aarch64-registered-target

; With semantic interposition (-fsemantic-interposition), a function that is
; not dso_local can be replaced when it is loaded, so the summary of a callee in
; another module is not used if it is not dso_local, even though it is the
; definition that prevails when linking. No parameter accesses are recorded in
; the summary of those. This does not depend on the linkage, which
; ipa-callee-linkage-lto2.ll covers without semantic interposition.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary -stack-safety-run %t/caller.ll -o %t/caller.bc
; RUN: opt -module-summary -stack-safety-run %t/callee.ll -o %t/callee.bc
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallSIExact,px \
; RUN:  -r %t/caller.bc,_CallSIExactLocal,px \
; RUN:  -r %t/caller.bc,_CallSIAlias,px \
; RUN:  -r %t/caller.bc,_CallSILocalAlias,px \
; RUN:  -r %t/caller.bc,_SIExact, \
; RUN:  -r %t/caller.bc,_SIExactLocal, \
; RUN:  -r %t/caller.bc,_SIAlias, \
; RUN:  -r %t/caller.bc,_SILocalAlias, \
; RUN:  -r %t/callee.bc,_SIExact,px \
; RUN:  -r %t/callee.bc,_SIExactLocal,px \
; RUN:  -r %t/callee.bc,_SIAlias,px \
; RUN:  -r %t/callee.bc,_SILocalAlias,px \
; RUN:    2>&1 | FileCheck %s

;--- caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @SIExact(ptr)
declare void @SIExactLocal(ptr)
declare void @SIAlias(ptr)
declare void @SILocalAlias(ptr)

; Not used, as the definition is not dso_local and the module has semantic
; interposition, so it may be replaced.
define void @CallSIExact() {
; CHECK-LABEL: @CallSIExact dso_preemptable{{$}}
; CHECK: [1]: full-set, @SIExact(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @SIExact(ptr %x)
  ret void
}

; Used, as the definition is dso_local, so it cannot be interposed.
define void @CallSIExactLocal() {
; CHECK-LABEL: @CallSIExactLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @SIExactLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @SIExactLocal(ptr %x)
  ret void
}

; The same through an alias of the function that is not dso_local.
define void @CallSIAlias() {
; CHECK-LABEL: @CallSIAlias dso_preemptable{{$}}
; CHECK: [1]: full-set, @SIAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @SIAlias(ptr %x)
  ret void
}

; Used through a dso_local alias of the function that is dso_local.
define void @CallSILocalAlias() {
; CHECK-LABEL: @CallSILocalAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @SILocalAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @SILocalAlias(ptr %x)
  ret void
}

;--- callee.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

; The module flag that clang emits for -fsemantic-interposition.
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"SemanticInterposition", i32 1}

define void @SIExact(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define dso_local void @SIExactLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}

@SIAlias = alias void (ptr), ptr @SIExact
@SILocalAlias = dso_local alias void (ptr), ptr @SIExactLocal
