; REQUIRES: aarch64-registered-target

; The summary of a callee in another module is used if it is the definition that
; prevails when linking, whatever its linkage and whether or not it is dso_local.
; An available_externally definition is never the one that is used.
;
; There is a single definition of each callee here. For several see
; ipa-prevailing-lto2.ll, and for aliases ipa-alias-chains-lto2.ll.
; Callees with attributes are in ipa-callee-attrs-lto2.ll.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary -stack-safety-run %t/caller.ll -o %t/caller.bc
; RUN: opt -module-summary -stack-safety-run %t/callee.ll -o %t/callee.bc
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallExact,px \
; RUN:  -r %t/caller.bc,_CallExactLocal,px \
; RUN:  -r %t/caller.bc,_CallWeak,px \
; RUN:  -r %t/caller.bc,_CallWeakLocal,px \
; RUN:  -r %t/caller.bc,_CallLinkOnce,px \
; RUN:  -r %t/caller.bc,_CallLinkOnceLocal,px \
; RUN:  -r %t/caller.bc,_CallLinkOnceODR,px \
; RUN:  -r %t/caller.bc,_CallLinkOnceODRLocal,px \
; RUN:  -r %t/caller.bc,_CallWeakODR,px \
; RUN:  -r %t/caller.bc,_CallWeakODRLocal,px \
; RUN:  -r %t/caller.bc,_CallAvailExt,px \
; RUN:  -r %t/caller.bc,_CallAvailExtLocal,px \
; RUN:  -r %t/caller.bc,_Exact, \
; RUN:  -r %t/caller.bc,_ExactLocal, \
; RUN:  -r %t/caller.bc,_Weak, \
; RUN:  -r %t/caller.bc,_WeakLocal, \
; RUN:  -r %t/caller.bc,_LinkOnce, \
; RUN:  -r %t/caller.bc,_LinkOnceLocal, \
; RUN:  -r %t/caller.bc,_LinkOnceODR, \
; RUN:  -r %t/caller.bc,_LinkOnceODRLocal, \
; RUN:  -r %t/caller.bc,_WeakODR, \
; RUN:  -r %t/caller.bc,_WeakODRLocal, \
; RUN:  -r %t/caller.bc,_AvailExt, \
; RUN:  -r %t/caller.bc,_AvailExtLocal, \
; RUN:  -r %t/callee.bc,_Exact,px \
; RUN:  -r %t/callee.bc,_ExactLocal,px \
; RUN:  -r %t/callee.bc,_Weak,px \
; RUN:  -r %t/callee.bc,_WeakLocal,px \
; RUN:  -r %t/callee.bc,_LinkOnce,px \
; RUN:  -r %t/callee.bc,_LinkOnceLocal,px \
; RUN:  -r %t/callee.bc,_LinkOnceODR,px \
; RUN:  -r %t/callee.bc,_LinkOnceODRLocal,px \
; RUN:  -r %t/callee.bc,_WeakODR,px \
; RUN:  -r %t/callee.bc,_WeakODRLocal,px \
; RUN:  -r %t/callee.bc,_AvailExt, \
; RUN:  -r %t/callee.bc,_AvailExtLocal, \
; RUN:    2>&1 | FileCheck %s

;--- caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @Exact(ptr)
declare void @ExactLocal(ptr)
declare void @Weak(ptr)
declare void @WeakLocal(ptr)
declare void @LinkOnce(ptr)
declare void @LinkOnceLocal(ptr)
declare void @LinkOnceODR(ptr)
declare void @LinkOnceODRLocal(ptr)
declare void @WeakODR(ptr)
declare void @WeakODRLocal(ptr)
declare void @AvailExt(ptr)
declare void @AvailExtLocal(ptr)

; The definition is used even though it is not dso_local.
define void @CallExact() {
; CHECK-LABEL: @CallExact dso_preemptable{{$}}
; CHECK: [1]: [0,1), @Exact(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @Exact(ptr %x)
  ret void
}

define void @CallWeak() {
; CHECK-LABEL: @CallWeak dso_preemptable{{$}}
; CHECK: [1]: [0,1), @Weak(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @Weak(ptr %x)
  ret void
}

define void @CallLinkOnce() {
; CHECK-LABEL: @CallLinkOnce dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LinkOnce(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LinkOnce(ptr %x)
  ret void
}

define void @CallLinkOnceODR() {
; CHECK-LABEL: @CallLinkOnceODR dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LinkOnceODR(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LinkOnceODR(ptr %x)
  ret void
}

define void @CallWeakODR() {
; CHECK-LABEL: @CallWeakODR dso_preemptable{{$}}
; CHECK: [1]: [0,1), @WeakODR(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @WeakODR(ptr %x)
  ret void
}

; ...except for an available_externally one, which is never the definition used.
define void @CallAvailExt() {
; CHECK-LABEL: @CallAvailExt dso_preemptable{{$}}
; CHECK: [1]: full-set, @AvailExt(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @AvailExt(ptr %x)
  ret void
}

; The same with definitions that are dso_local.
define void @CallExactLocal() {
; CHECK-LABEL: @CallExactLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @ExactLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ExactLocal(ptr %x)
  ret void
}

define void @CallWeakLocal() {
; CHECK-LABEL: @CallWeakLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @WeakLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @WeakLocal(ptr %x)
  ret void
}

define void @CallLinkOnceLocal() {
; CHECK-LABEL: @CallLinkOnceLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LinkOnceLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LinkOnceLocal(ptr %x)
  ret void
}

define void @CallLinkOnceODRLocal() {
; CHECK-LABEL: @CallLinkOnceODRLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @LinkOnceODRLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @LinkOnceODRLocal(ptr %x)
  ret void
}

define void @CallWeakODRLocal() {
; CHECK-LABEL: @CallWeakODRLocal dso_preemptable{{$}}
; CHECK: [1]: [0,1), @WeakODRLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @WeakODRLocal(ptr %x)
  ret void
}

define void @CallAvailExtLocal() {
; CHECK-LABEL: @CallAvailExtLocal dso_preemptable{{$}}
; CHECK: [1]: full-set, @AvailExtLocal(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @AvailExtLocal(ptr %x)
  ret void
}

;--- callee.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define void @Exact(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define weak void @Weak(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define linkonce void @LinkOnce(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define linkonce_odr void @LinkOnceODR(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define weak_odr void @WeakODR(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define available_externally void @AvailExt(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define dso_local void @ExactLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define weak dso_local void @WeakLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define linkonce dso_local void @LinkOnceLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define linkonce_odr dso_local void @LinkOnceODRLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define weak_odr dso_local void @WeakODRLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define available_externally dso_local void @AvailExtLocal(ptr %p) {
  store i8 0, ptr %p
  ret void
}
