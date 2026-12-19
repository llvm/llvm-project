; REQUIRES: aarch64-registered-target

; Uses the current ThinLTO API (lto::LTO, via llvm-lto2).
;
; The GUID of a function with local linkage has the name of the source file in
; it, so two files with the same name that have a local function with the same
; name have the same GUID. Each of them is only visible to its own module, and
; that is the one that the accesses of the function that calls it are combined
; with. The functions that call them are dso_local, so that the result does not
; depend on how the summary of a callee that is not dso_local is used.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary -stack-safety-run -stack-safety-run %t/a.ll -o %t/a.bc
; RUN: opt -module-summary -stack-safety-run -stack-safety-run %t/b.ll -o %t/b.bc
; RUN: opt -module-summary -stack-safety-run -stack-safety-run %t/caller.ll -o %t/caller.bc
; RUN: llvm-lto2 run %t/caller.bc %t/a.bc %t/b.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallA,px -r %t/caller.bc,_CallB,px \
; RUN:  -r %t/caller.bc,_ForwardA, -r %t/caller.bc,_ForwardB, \
; RUN:  -r %t/a.bc,_ForwardA,px -r %t/b.bc,_ForwardB,px \
; RUN:    2>&1 | FileCheck %s

;--- caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @ForwardA(ptr)
declare void @ForwardB(ptr)

define void @CallA() {
; CHECK-LABEL: @CallA dso_preemptable{{$}}
; CHECK: [1]: [0,1), @ForwardA(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ForwardA(ptr %x)
  ret void
}

define void @CallB() {
; CHECK-LABEL: @CallB dso_preemptable{{$}}
; CHECK: [1]: [0,8), @ForwardB(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @ForwardB(ptr %x)
  ret void
}

;--- a.ll
source_filename = "same.c"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define internal void @f(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define dso_local void @ForwardA(ptr %p) {
  call void @f(ptr %p)
  ret void
}

;--- b.ll
source_filename = "same.c"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define internal void @f(ptr %p) {
  store i64 0, ptr %p
  ret void
}

define dso_local void @ForwardB(ptr %p) {
  call void @f(ptr %p)
  ret void
}
