; REQUIRES: aarch64-registered-target

; Calls through aliases, which can have any linkage and can point to other
; aliases. The summary that is used is that of the function at the end of the
; chain, if it is the definition that prevails when linking, so an attribute of
; the function (noipa) applies to all of the aliases that lead to it.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary -stack-safety-run %t/caller.ll -o %t/caller.bc
; RUN: opt -module-summary -stack-safety-run %t/callee.ll -o %t/callee.bc
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallExternalAlias,px \
; RUN:  -r %t/caller.bc,_CallWeakAlias,px \
; RUN:  -r %t/caller.bc,_CallLinkOnceAlias,px \
; RUN:  -r %t/caller.bc,_CallLinkOnceODRAlias,px \
; RUN:  -r %t/caller.bc,_CallWeakODRAlias,px \
; RUN:  -r %t/caller.bc,_CallChainWeak,px \
; RUN:  -r %t/caller.bc,_CallChainLinkOnceODR,px \
; RUN:  -r %t/caller.bc,_CallChainExternal,px \
; RUN:  -r %t/caller.bc,_CallLocalWeakAlias,px \
; RUN:  -r %t/caller.bc,_CallLocalChain,px \
; RUN:  -r %t/caller.bc,_CallNoIPAAlias,px \
; RUN:  -r %t/caller.bc,_CallNoIPAChain,px \
; RUN:  -r %t/caller.bc,_CallNoBuiltinAlias,px \
; RUN:  -r %t/caller.bc,_CallLocalNoIPAAlias,px \
; RUN:  -r %t/caller.bc,_CallLocalNoBuiltinChain,px \
; RUN:  -r %t/caller.bc,_ExternalAlias, \
; RUN:  -r %t/caller.bc,_WeakAlias, \
; RUN:  -r %t/caller.bc,_LinkOnceAlias, \
; RUN:  -r %t/caller.bc,_LinkOnceODRAlias, \
; RUN:  -r %t/caller.bc,_WeakODRAlias, \
; RUN:  -r %t/caller.bc,_ChainWeak, \
; RUN:  -r %t/caller.bc,_ChainLinkOnceODR, \
; RUN:  -r %t/caller.bc,_ChainExternal, \
; RUN:  -r %t/caller.bc,_LocalWeakAlias, \
; RUN:  -r %t/caller.bc,_LocalChain, \
; RUN:  -r %t/caller.bc,_NoIPAAlias, \
; RUN:  -r %t/caller.bc,_NoIPAChain, \
; RUN:  -r %t/caller.bc,_NoBuiltinAlias, \
; RUN:  -r %t/caller.bc,_LocalNoIPAAlias, \
; RUN:  -r %t/caller.bc,_LocalNoBuiltinChain, \
; RUN:  -r %t/callee.bc,_ExternalAlias,px \
; RUN:  -r %t/callee.bc,_WeakAlias,px \
; RUN:  -r %t/callee.bc,_LinkOnceAlias,px \
; RUN:  -r %t/callee.bc,_LinkOnceODRAlias,px \
; RUN:  -r %t/callee.bc,_WeakODRAlias,px \
; RUN:  -r %t/callee.bc,_ChainWeak,px \
; RUN:  -r %t/callee.bc,_ChainLinkOnceODR,px \
; RUN:  -r %t/callee.bc,_ChainExternal,px \
; RUN:  -r %t/callee.bc,_LocalWeakAlias,px \
; RUN:  -r %t/callee.bc,_LocalChain,px \
; RUN:  -r %t/callee.bc,_NoIPAAlias,px \
; RUN:  -r %t/callee.bc,_NoIPAChain,px \
; RUN:  -r %t/callee.bc,_NoBuiltinAlias,px \
; RUN:  -r %t/callee.bc,_LocalNoIPAAlias,px \
; RUN:  -r %t/callee.bc,_LocalNoBuiltinChain,px \
; RUN:  -r %t/callee.bc,_Target,px \
; RUN:  -r %t/callee.bc,_LocalTarget,px \
; RUN:  -r %t/callee.bc,_LocalExternalAlias,px \
; RUN:  -r %t/callee.bc,_NoIPATarget,px \
; RUN:  -r %t/callee.bc,_NoBuiltinTarget,px \
; RUN:  -r %t/callee.bc,_LocalNoIPATarget,px \
; RUN:  -r %t/callee.bc,_LocalNoBuiltinTarget,px \
; RUN:  -r %t/callee.bc,_LocalNoBuiltinAlias,px \
; RUN:    2>&1 | FileCheck %s

;--- caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @ExternalAlias(ptr)
declare void @WeakAlias(ptr)
declare void @LinkOnceAlias(ptr)
declare void @LinkOnceODRAlias(ptr)
declare void @WeakODRAlias(ptr)
declare void @ChainWeak(ptr)
declare void @ChainLinkOnceODR(ptr)
declare void @ChainExternal(ptr)
declare void @LocalWeakAlias(ptr)
declare void @LocalChain(ptr)
declare void @NoIPAAlias(ptr)
declare void @NoIPAChain(ptr)
declare void @NoBuiltinAlias(ptr)
declare void @LocalNoIPAAlias(ptr)
declare void @LocalNoBuiltinChain(ptr)

; Aliases of every linkage, and chains of aliases of different linkages (an alias
; can not point to an interposable alias, so the weak and linkonce ones are only
; at the start of a chain, or the ODR ones in the middle).
define void @CallExternalAlias() {
; CHECK-LABEL: @CallExternalAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @ExternalAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ExternalAlias(ptr %x)
  ret void
}

define void @CallWeakAlias() {
; CHECK-LABEL: @CallWeakAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @WeakAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @WeakAlias(ptr %x)
  ret void
}

define void @CallLinkOnceAlias() {
; CHECK-LABEL: @CallLinkOnceAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LinkOnceAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LinkOnceAlias(ptr %x)
  ret void
}

define void @CallLinkOnceODRAlias() {
; CHECK-LABEL: @CallLinkOnceODRAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LinkOnceODRAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LinkOnceODRAlias(ptr %x)
  ret void
}

define void @CallWeakODRAlias() {
; CHECK-LABEL: @CallWeakODRAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @WeakODRAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @WeakODRAlias(ptr %x)
  ret void
}

define void @CallChainWeak() {
; CHECK-LABEL: @CallChainWeak dso_preemptable{{$}}
; CHECK: [1]: [0,1), @ChainWeak(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ChainWeak(ptr %x)
  ret void
}

define void @CallChainLinkOnceODR() {
; CHECK-LABEL: @CallChainLinkOnceODR dso_preemptable{{$}}
; CHECK: [1]: [0,1), @ChainLinkOnceODR(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ChainLinkOnceODR(ptr %x)
  ret void
}

define void @CallChainExternal() {
; CHECK-LABEL: @CallChainExternal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @ChainExternal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ChainExternal(ptr %x)
  ret void
}

; The same with dso_local aliases.
define void @CallLocalWeakAlias() {
; CHECK-LABEL: @CallLocalWeakAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LocalWeakAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LocalWeakAlias(ptr %x)
  ret void
}

define void @CallLocalChain() {
; CHECK-LABEL: @CallLocalChain dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LocalChain(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LocalChain(ptr %x)
  ret void
}

; The function at the end of the chain is noipa, so the callee is not used,
; however the alias is reached.
define void @CallNoIPAAlias() {
; CHECK-LABEL: @CallNoIPAAlias dso_preemptable{{$}}
; CHECK: [1]: full-set, @NoIPAAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoIPAAlias(ptr %x)
  ret void
}

define void @CallNoIPAChain() {
; CHECK-LABEL: @CallNoIPAChain dso_preemptable{{$}}
; CHECK: [1]: full-set, @NoIPAChain(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoIPAChain(ptr %x)
  ret void
}

; The same, with everything dso_local.
define void @CallLocalNoIPAAlias() {
; CHECK-LABEL: @CallLocalNoIPAAlias dso_preemptable{{$}}
; CHECK: [1]: full-set, @LocalNoIPAAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LocalNoIPAAlias(ptr %x)
  ret void
}

; nobuiltin is intentionally not looked at, so a nobuiltin function at the end of
; the chain is used like any other.
define void @CallNoBuiltinAlias() {
; CHECK-LABEL: @CallNoBuiltinAlias dso_preemptable{{$}}
; CHECK: [1]: [0,1), @NoBuiltinAlias(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @NoBuiltinAlias(ptr %x)
  ret void
}

; The same with dso_local definitions.
define void @CallLocalNoBuiltinChain() {
; CHECK-LABEL: @CallLocalNoBuiltinChain dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LocalNoBuiltinChain(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LocalNoBuiltinChain(ptr %x)
  ret void
}

;--- callee.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define void @Target(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define dso_local void @LocalTarget(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define void @NoIPATarget(ptr %p) noipa {
  store i8 0, ptr %p
  ret void
}

define void @NoBuiltinTarget(ptr %p) nobuiltin {
  store i8 0, ptr %p
  ret void
}

define dso_local void @LocalNoIPATarget(ptr %p) noipa {
  store i8 0, ptr %p
  ret void
}

define dso_local void @LocalNoBuiltinTarget(ptr %p) nobuiltin {
  store i8 0, ptr %p
  ret void
}

@LocalExternalAlias = dso_local alias void (ptr), ptr @LocalTarget
@LocalNoBuiltinAlias = dso_local alias void (ptr), ptr @LocalNoBuiltinTarget

@ExternalAlias = alias void (ptr), ptr @Target
@WeakAlias = weak alias void (ptr), ptr @Target
@LinkOnceAlias = linkonce alias void (ptr), ptr @Target
@LinkOnceODRAlias = linkonce_odr alias void (ptr), ptr @Target
@WeakODRAlias = weak_odr alias void (ptr), ptr @Target
@ChainWeak = weak alias void (ptr), ptr @ExternalAlias
@ChainLinkOnceODR = linkonce_odr alias void (ptr), ptr @WeakODRAlias
@ChainExternal = alias void (ptr), ptr @WeakODRAlias
@LocalWeakAlias = weak dso_local alias void (ptr), ptr @LocalTarget
@LocalChain = weak dso_local alias void (ptr), ptr @LocalExternalAlias
@NoIPAAlias = alias void (ptr), ptr @NoIPATarget
@NoIPAChain = weak alias void (ptr), ptr @NoIPAAlias
@NoBuiltinAlias = alias void (ptr), ptr @NoBuiltinTarget
@LocalNoIPAAlias = dso_local alias void (ptr), ptr @LocalNoIPATarget
@LocalNoBuiltinChain = weak dso_local alias void (ptr), ptr @LocalNoBuiltinAlias
