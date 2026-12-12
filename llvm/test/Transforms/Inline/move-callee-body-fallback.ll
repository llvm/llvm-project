; RUN: opt -S -passes='cgscc(inline)' < %s | FileCheck %s --check-prefixes=CHECK,MOVE
; RUN: opt -S -passes='cgscc(inline)' -inline-move-callee-body=0 < %s | FileCheck %s --check-prefixes=CHECK,CLONE

; The body of a callee is cloned if inlining needs the mapping from the
; original instructions. Cloned values have the .i suffix.

define internal i32 @moved_callee(i32 %x) {
  %add = add i32 %x, 1
  ret i32 %add
}

define i32 @moved_caller(i32 %v) {
; CHECK-LABEL: define i32 @moved_caller(
; MOVE: %add = add i32 %v, 1
; CLONE: %add.i = add i32 %v, 1
  %r = call i32 @moved_callee(i32 %v)
  ret i32 %r
}

define internal i32 @deopt_callee(i32 %x) {
  %add = add i32 %x, 1
  ret i32 %add
}

define i32 @deopt_caller(i32 %v) {
; CHECK-LABEL: define i32 @deopt_caller(
; CHECK: %add.i = add i32 %v, 1
  %r = call i32 @deopt_callee(i32 %v) [ "deopt"(i32 0) ]
  ret i32 %r
}

define internal i32 @callsite_callee(i32 %x) {
  %add = add i32 %x, 1
  ret i32 %add
}

define i32 @callsite_caller(i32 %v) {
; CHECK-LABEL: define i32 @callsite_caller(
; CHECK: %add.i = add i32 %v, 1
  %r = call i32 @callsite_callee(i32 %v), !callsite !0
  ret i32 %r
}

define internal i32 @alloc_token_callee(i32 %x) {
  %add = add i32 %x, 1
  ret i32 %add
}

define i32 @alloc_token_caller(i32 %v) {
; CHECK-LABEL: define i32 @alloc_token_caller(
; CHECK: %add.i = add i32 %v, 1
  %r = call i32 @alloc_token_callee(i32 %v), !alloc_token !1
  ret i32 %r
}

define internal float @strictfp_callee(float %x) {
  %add = fadd float %x, 1.0
  ret float %add
}

define float @strictfp_caller(float %v) strictfp {
; CHECK-LABEL: define float @strictfp_caller(
; CHECK: %add.i = call float @llvm.experimental.constrained.fadd.f32(
  %r = call float @strictfp_callee(float %v) strictfp
  ret float %r
}

define internal i32 @noalias_callee(ptr %p) {
  %load = load i32, ptr %p
  ret i32 %load
}

define i32 @noalias_caller(ptr %q) {
; CHECK-LABEL: define i32 @noalias_caller(
; CHECK: %load.i = load i32, ptr %q
  %r = call i32 @noalias_callee(ptr noalias %q)
  ret i32 %r
}

define internal i32 @noalias_unused_callee(ptr %p, i32 %x) {
  %add = add i32 %x, 1
  ret i32 %add
}

define i32 @noalias_unused_caller(ptr %q, i32 %v) {
; CHECK-LABEL: define i32 @noalias_unused_caller(
; MOVE: %add = add i32 %v, 1
; CLONE: %add.i = add i32 %v, 1
  %r = call i32 @noalias_unused_callee(ptr noalias %q, i32 %v)
  ret i32 %r
}

define internal i32 @entry_count_callee(i32 %x) !prof !2 {
  %add = add i32 %x, 1
  ret i32 %add
}

define i32 @entry_count_caller(i32 %v) {
; CHECK-LABEL: define i32 @entry_count_caller(
; CHECK: %add.i = add i32 %v, 1
  %r = call i32 @entry_count_callee(i32 %v)
  ret i32 %r
}

define internal i32 @same_scc_callee(i32 %x) {
  %add = add i32 %x, 1
  %r = call i32 @same_scc_caller(i32 %add) noinline
  ret i32 %r
}

define i32 @same_scc_caller(i32 %v) {
; CHECK-LABEL: define i32 @same_scc_caller(
; CHECK: %add.i = add i32 %v, 1
  %r = call i32 @same_scc_callee(i32 %v)
  ret i32 %r
}

!0 = !{i64 1}
!1 = !{!"int", i1 false}
!2 = !{!"function_entry_count", i64 100}
