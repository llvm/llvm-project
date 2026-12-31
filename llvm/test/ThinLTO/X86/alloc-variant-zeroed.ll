;; End-to-end ThinLTO and Regular LTO test for "alloc-variant-zeroed":
;; 1. When a live function calls an allocator with "alloc-variant-zeroed",
;;    the zeroed variant defined in another module is kept live and external
;;    so backend DeadStoreElimination can safely rewrite alloc + memset(0)
;;    into a call to the zeroed variant.
;; 2. When only a dead function calls an allocator with "alloc-variant-zeroed",
;;    both the allocator and its zeroed variant are dead-stripped.
;; 3. Regular LTO handles implicit "alloc-variant-zeroed" symbols cleanly.

; REQUIRES: x86-registered-target
; RUN: split-file %s %t

; ThinLTO:
; RUN: opt -module-summary %t/caller.ll -o %t/caller.bc
; RUN: opt -module-summary %t/alloc.ll -o %t/alloc.bc
; RUN: llvm-lto2 run %t/caller.bc %t/alloc.bc -o %t/thin.out -save-temps \
; RUN:   -r %t/caller.bc,live_caller,px \
; RUN:   -r %t/caller.bc,dead_caller,pl \
; RUN:   -r %t/caller.bc,my_alloc,l \
; RUN:   -r %t/caller.bc,my_alloc_zeroed,l \
; RUN:   -r %t/caller.bc,dead_alloc,l \
; RUN:   -r %t/caller.bc,dead_alloc_zeroed,l \
; RUN:   -r %t/alloc.bc,my_alloc,pl \
; RUN:   -r %t/alloc.bc,my_alloc_zeroed,pl \
; RUN:   -r %t/alloc.bc,dead_alloc,pl \
; RUN:   -r %t/alloc.bc,dead_alloc_zeroed,pl
; RUN: llvm-nm %t/thin.out.2 | FileCheck --check-prefix=THIN-NM %s
; RUN: llvm-dis %t/thin.out.1.4.opt.bc -o - | FileCheck --check-prefix=THIN-IR %s

; Regular LTO:
; RUN: opt %t/caller.ll -o %t/caller.reg.bc
; RUN: opt %t/alloc.ll -o %t/alloc.reg.bc
; RUN: llvm-lto2 run %t/caller.reg.bc %t/alloc.reg.bc -o %t/reg.out \
; RUN:   -r %t/caller.reg.bc,live_caller,px \
; RUN:   -r %t/caller.reg.bc,dead_caller,pl \
; RUN:   -r %t/caller.reg.bc,my_alloc,l \
; RUN:   -r %t/caller.reg.bc,my_alloc_zeroed,l \
; RUN:   -r %t/caller.reg.bc,dead_alloc,l \
; RUN:   -r %t/caller.reg.bc,dead_alloc_zeroed,l \
; RUN:   -r %t/alloc.reg.bc,my_alloc,pl \
; RUN:   -r %t/alloc.reg.bc,my_alloc_zeroed,pl \
; RUN:   -r %t/alloc.reg.bc,dead_alloc,pl \
; RUN:   -r %t/alloc.reg.bc,dead_alloc_zeroed,pl
; RUN: llvm-nm %t/reg.out.0 | FileCheck --check-prefix=REG-NM %s

; my_alloc_zeroed must remain externally visible (T, not t) in alloc's object,
; while dead_alloc and dead_alloc_zeroed must both be dead-stripped.
; THIN-NM-NOT: dead_alloc
; THIN-NM-NOT: dead_alloc_zeroed
; THIN-NM:     T my_alloc_zeroed
; THIN-NM-NOT: dead_alloc

; Backend DSE in caller's ThinLTO backend rewrites my_alloc + memset(0) to
; my_alloc_zeroed.
; THIN-IR-LABEL: define ptr @live_caller(
; THIN-IR:         call ptr @my_alloc_zeroed(i64 %n, i64 %a)
; THIN-IR-NOT:     call ptr @my_alloc(

; REG-NM: T live_caller

;--- caller.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @my_alloc(i64, i64) allockind("alloc,uninitialized,aligned") allocsize(0) "alloc-family"="my_alloc" "alloc-variant-zeroed"="my_alloc_zeroed"
declare ptr @dead_alloc(i64, i64) allockind("alloc,uninitialized,aligned") allocsize(0) "alloc-family"="dead_alloc" "alloc-variant-zeroed"="dead_alloc_zeroed"
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define ptr @live_caller(i64 %n, i64 %a) {
  %p = call ptr @my_alloc(i64 %n, i64 %a)
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 %n, i1 false)
  ret ptr %p
}

define ptr @dead_caller(i64 %n, i64 %a) {
  %p = call ptr @dead_alloc(i64 %n, i64 %a)
  ret ptr %p
}

;--- alloc.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Weak linkage prevents inlining @my_alloc into @live_caller, matching Rust's
; remap_alloc.rs shim.
define weak ptr @my_alloc(i64 %n, i64 %a) {
  ret ptr null
}

define ptr @my_alloc_zeroed(i64 %n, i64 %a) {
  ret ptr null
}

define weak ptr @dead_alloc(i64 %n, i64 %a) {
  ret ptr null
}

define ptr @dead_alloc_zeroed(i64 %n, i64 %a) {
  ret ptr null
}
