;; Test that null vtable slots are not considered call targets.

;; Index based WPD
;; Generate unsplit module with summary for ThinLTO index-based WPD.
; RUN: opt -passes=assign-guid --thinlto-bc -o %t1a.o %s
; RUN: llvm-lto2 run %t1a.o -save-temps -pass-remarks=. \
; RUN:   -whole-program-visibility \
; RUN:   -o %t3a \
; RUN:   -r=%t1a.o,null_slot,plx \
; RUN:   -r=%t1a.o,null_pointer_is_valid,plx \
; RUN:   -r=%t1a.o,vtable1,p \
; RUN:   -r=%t1a.o,vtable2,p \
; RUN:   -r=%t1a.o,vf1,p \
; RUN:   2>&1 | FileCheck %s --check-prefix=REMARK-INDEX
; RUN: llvm-dis %t3a.1.4.opt.bc -o - | FileCheck %s --check-prefixes=CHECK,INDEX

;; Hybrid WPD
;; Generate split module with summary for hybrid Thin/Regular LTO WPD.
; RUN: opt -passes=assign-guid --thinlto-bc --thinlto-split-lto-unit -o %t1b.o %s
; RUN: llvm-lto2 run %t1b.o -save-temps -pass-remarks=. \
; RUN:   -whole-program-visibility \
; RUN:   -o %t3b \
; RUN:   -r=%t1b.o,null_slot,plx \
; RUN:   -r=%t1b.o,null_pointer_is_valid,plx \
; RUN:   -r=%t1b.o,vtable1, \
; RUN:   -r=%t1b.o,vtable2, \
; RUN:   -r=%t1b.o,vf1,p \
; RUN:   -r=%t1b.o,vtable1,p \
; RUN:   -r=%t1b.o,vtable2,p \
; RUN:   -r=%t1b.o,vf1, \
; RUN:   2>&1 | FileCheck %s --check-prefix=REMARK-HYBRID --allow-empty
; RUN: llvm-dis %t3b.1.4.opt.bc -o - | FileCheck %s --check-prefixes=CHECK,HYBRID

; REMARK-INDEX: single-impl: devirtualized a call to vf1
; REMARK-INDEX: single-impl: devirtualized a call to vf1
; REMARK-INDEX-NOT: single-impl

;; Hybrid can't know whether calling NULL is defined for some caller.
; REMARK-HYBRID-NOT: single-impl

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@vtable1 = constant <{ [8 x i8] }> zeroinitializer, !type !0, !vcall_visibility !1
@vtable2 = constant { [1 x ptr] } { [1 x ptr] [ptr @vf1] }, !type !0, !vcall_visibility !1

;; Prevent the vtables from being dead code eliminated.
@llvm.used = appending global [2 x ptr] [ptr @vtable1, ptr @vtable2]

; CHECK-LABEL: define {{.*}}void @null_slot(
define void @null_slot(ptr %obj) {
  %vtable = load ptr, ptr %obj
  %pair = call { ptr, i1 } @llvm.type.checked.load(ptr %vtable, i32 0, metadata !"typeid1")
  %fptr = extractvalue { ptr, i1 } %pair, 0
  ; INDEX: call void @vf1(ptr %obj)
  ; HYBRID: call void %{{[0-9]+}}(
  call void %fptr(ptr %obj)
  ret void
}

; CHECK-LABEL: define {{.*}}void @null_pointer_is_valid(
define void @null_pointer_is_valid(ptr %obj) null_pointer_is_valid {
  %vtable = load ptr, ptr %obj
  %pair = call { ptr, i1 } @llvm.type.checked.load(ptr %vtable, i32 0, metadata !"typeid1")
  %fptr = extractvalue { ptr, i1 } %pair, 0
  ;; FIXME: index-based WPD ignores null slots even when null is valid.
  ; INDEX: call void @vf1(ptr %obj)
  ; HYBRID: call void %{{[0-9]+}}(
  call void %fptr(ptr %obj)
  ret void
}

define void @vf1(ptr %this) #0 {
  ret void
}

;; Make sure we don't inline or otherwise optimize out the direct calls.
attributes #0 = { noinline optnone }

!0 = !{i64 0, !"typeid1"}
!1 = !{i64 0}
