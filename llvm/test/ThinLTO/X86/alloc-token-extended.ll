; Test that extended AllocToken coverage of calls in one module does not leak
; onto other calls via ThinLTO importing and inlining.
;
; RUN: rm -rf %t && mkdir -p %t
; RUN: opt -module-summary %s -o %t/normal.bc
; RUN: opt -module-summary %p/Inputs/alloc-token-extended.ll -o %t/ext.bc
; RUN: llvm-lto2 run %t/normal.bc %t/ext.bc -o %t/out -save-temps \
; RUN:   -r=%t/normal.bc,caller,px \
; RUN:   -r=%t/normal.bc,helper_from_ext, \
; RUN:   -r=%t/normal.bc,unshimmed_custom_alloc, \
; RUN:   -r=%t/ext.bc,helper_from_ext,px \
; RUN:   -r=%t/ext.bc,ext_alloc,
; RUN: llvm-dis %t/out.1.4.opt.bc -o - | FileCheck %s

; The inlined call from @helper_from_ext keeps extended coverage; the caller's
; own call does not gain it.
; CHECK-LABEL: define {{.*}} @caller(
; CHECK-DAG: call ptr @__alloc_token_ext_alloc(i64 4,
; CHECK-DAG: call ptr @unshimmed_custom_alloc(i64 4)
; CHECK-NOT: !"alloc-token-extended"

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @unshimmed_custom_alloc(i64)
declare ptr @helper_from_ext()

define ptr @caller() sanitize_alloc_token {
  %a = call ptr @helper_from_ext()
  %b = call ptr @unshimmed_custom_alloc(i64 4), !alloc_token !0
  %c = icmp ne ptr %a, null
  %r = select i1 %c, ptr %a, ptr %b
  ret ptr %r
}

!0 = !{!"int", i1 false}
