;; Tests that calls to allocators carrying "alloc-variant-zeroed" (on either
;; the callee declaration or the call site) record a reference edge to the
;; named zeroed variant in the module summary.

; RUN: opt -module-summary %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @my_alloc(i64, i64) allockind("alloc,uninitialized,aligned") "alloc-family"="my_alloc" "alloc-variant-zeroed"="my_alloc_zeroed"
declare ptr @cs_alloc(i64) allockind("alloc,uninitialized") "alloc-family"="cs_alloc"
declare ptr @escaped_alloc(i64) allockind("alloc,uninitialized") "alloc-family"="escaped_alloc" "alloc-variant-zeroed"="\01escaped_alloc_zeroed"
declare ptr @local_alloc(i64) allockind("alloc,uninitialized") "alloc-family"="local_alloc" "alloc-variant-zeroed"="local_alloc_zeroed"

define internal ptr @local_alloc_zeroed(i64 %n) allockind("alloc,zeroed") "alloc-family"="local_alloc" {
  ret ptr null
}

define ptr @caller_decl(i64 %n, i64 %a) {
  %p = call ptr @my_alloc(i64 %n, i64 %a)
  ret ptr %p
}

define ptr @caller_callsite(i64 %n) {
  %p = call ptr @cs_alloc(i64 %n) "alloc-variant-zeroed"="cs_alloc_zeroed"
  ret ptr %p
}

define ptr @caller_escaped(i64 %n) {
  %p = call ptr @escaped_alloc(i64 %n)
  ret ptr %p
}

define ptr @caller_local(i64 %n) {
  %p = call ptr @local_alloc(i64 %n)
  ret ptr %p
}

define void @caller_none() {
  ret void
}

; External target not declared in this module is referenced by GUID.
; CHECK-DAG: ^[[ZEROED_EXT:[0-9]+]] = gv: (guid: 14119920845065876374)
; CHECK-DAG: ^[[MY_ALLOC:[0-9]+]] = gv: (name: "my_alloc")
; CHECK-DAG: gv: (name: "caller_decl", summaries: (function: (module: ^0, flags: ({{.*}}), insts: 2, calls: ((callee: ^[[MY_ALLOC]])), refs: (^[[ZEROED_EXT]]))))

; Call-site attribute also adds a reference edge by GUID.
; CHECK-DAG: ^[[CS_ZEROED:[0-9]+]] = gv: (guid: 2331978547584528961)
; CHECK-DAG: ^[[CS_ALLOC:[0-9]+]] = gv: (name: "cs_alloc")
; CHECK-DAG: gv: (name: "caller_callsite", summaries: (function: (module: ^0, flags: ({{.*}}), insts: 2, calls: ((callee: ^[[CS_ALLOC]])), refs: (^[[CS_ZEROED]]))))

; Leading \01 mangling escape is stripped when computing the GUID.
; CHECK-DAG: ^[[ESC_ZEROED:[0-9]+]] = gv: (guid: 3457613067839457059)
; CHECK-DAG: ^[[ESC_ALLOC:[0-9]+]] = gv: (name: "escaped_alloc")
; CHECK-DAG: gv: (name: "caller_escaped", summaries: (function: (module: ^0, flags: ({{.*}}), insts: 2, calls: ((callee: ^[[ESC_ALLOC]])), refs: (^[[ESC_ZEROED]]))))

; In-module local zeroed variant is referenced via its GlobalValue summary entry.
; CHECK-DAG: ^[[LOCAL_ZEROED:[0-9]+]] = gv: (name: "local_alloc_zeroed", summaries: (function: (module: ^0, flags: (linkage: internal{{.*}}), insts: 1)))
; CHECK-DAG: ^[[LOCAL_ALLOC:[0-9]+]] = gv: (name: "local_alloc")
; CHECK-DAG: gv: (name: "caller_local", summaries: (function: (module: ^0, flags: ({{.*}}), insts: 2, calls: ((callee: ^[[LOCAL_ALLOC]])), refs: (^[[LOCAL_ZEROED]]))))

; Function without allocator calls has no reference edges.
; CHECK-DAG: gv: (name: "caller_none", summaries: (function: (module: ^0, flags: ({{.*}}), insts: 1)))
