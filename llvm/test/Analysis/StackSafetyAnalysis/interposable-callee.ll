; The summary of a callee is only used if the callee has an exact definition,
; which is not true for weak, ODR, available_externally, noipa, or
; interposable definitions.
; RUN: opt -passes=print-stack-safety -disable-output %s 2>&1 | FileCheck %s --check-prefixes=CHECK,DEFAULT
; With semantic interposition, a callee that is not dso_local can be replaced.
; RUN: sed 's/^;ADD;//' %s | opt -passes=print-stack-safety -disable-output 2>&1 | FileCheck %s --check-prefixes=CHECK,SI

target triple = "arm64-apple-macosx"

; The module flag clang emits for -fsemantic-interposition.
;ADD;!llvm.module.flags = !{!0}
;ADD;!0 = !{i32 1, !"SemanticInterposition", i32 1}

; Note: Mach-O does not set dso_local for default-visibility definitions.
define void @callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

; Explicitly dso_local, so it cannot be interposed even with semantic
; interposition.
define dso_local void @local_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

; Weak definitions can always be replaced.
define weak void @weak_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

; An ODR definition may be replaced by an equivalent, differently compiled one.
define linkonce_odr void @odr_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define weak_odr void @weak_odr_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

; An available_externally definition is not the one that is used, even if it is
; dso_local.
define available_externally dso_local void @avail_ext_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

; noipa functions are not analyzed interprocedurally.
define void @noipa_callee(ptr %p) noipa {
  store i32 0, ptr %p, align 4
  ret void
}

; CHECK-LABEL: @caller
define void @caller() {
; DEFAULT: a[4]: [0,4), @callee(arg0, [0,1))
; SI: a[4]: full-set, @callee(arg0, [0,1))
; CHECK: b[4]: [0,4), @local_callee(arg0, [0,1))
; CHECK: c[4]: full-set, @weak_callee(arg0, [0,1))
; CHECK: d[4]: full-set, @odr_callee(arg0, [0,1))
; CHECK: e[4]: full-set, @weak_odr_callee(arg0, [0,1))
; CHECK: f[4]: full-set, @noipa_callee(arg0, [0,1))
; CHECK: g[4]: full-set, @avail_ext_callee(arg0, [0,1))
  %a = alloca i32, align 4
  %b = alloca i32, align 4
  %c = alloca i32, align 4
  %d = alloca i32, align 4
  %e = alloca i32, align 4
  %f = alloca i32, align 4
  %g = alloca i32, align 4
  call void @callee(ptr %a)
  call void @local_callee(ptr %b)
  call void @weak_callee(ptr %c)
  call void @odr_callee(ptr %d)
  call void @weak_odr_callee(ptr %e)
  call void @noipa_callee(ptr %f)
  call void @avail_ext_callee(ptr %g)
  ret void
}
