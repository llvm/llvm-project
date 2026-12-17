; Non-LTO StackSafety checks for findCalleeInModule across linkage, dso_local,
; alias, attribute, and SemanticInterposition combinations.
; Check prefixes, by RUN configuration:
;   DEFAULT = neither SemanticInterposition nor -stack-safety-use-exact-definition
;   SI = SemanticInterposition
;   EXACT = -stack-safety-use-exact-definition
;   NOEXACT / NOSI = the option / SemanticInterposition is off
;   SI-OR-EXACT = SemanticInterposition and/or -stack-safety-use-exact-definition
; RUN: opt -passes=print-stack-safety -disable-output %s 2>&1 | FileCheck %s --check-prefixes=CHECK,DEFAULT,NOEXACT,NOSI
; RUN: sed 's/^;ADD;//' %s | opt -passes=print-stack-safety -disable-output 2>&1 | FileCheck %s --check-prefixes=CHECK,SI,NOEXACT,SI-OR-EXACT
; RUN: opt -passes=print-stack-safety -stack-safety-use-exact-definition -disable-output %s 2>&1 | FileCheck %s --check-prefixes=CHECK,EXACT,NOSI,SI-OR-EXACT
; RUN: sed 's/^;ADD;//' %s | opt -passes=print-stack-safety -stack-safety-use-exact-definition -disable-output 2>&1 | FileCheck %s --check-prefixes=CHECK,EXACT,SI,SI-OR-EXACT

target triple = "aarch64-unknown-linux"

;ADD;!llvm.module.flags = !{!0}
;ADD;!0 = !{i32 1, !"SemanticInterposition", i32 1}

define dso_local void @local_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define dso_preemptable void @preemptable_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define linkonce_odr dso_local void @linkonce_odr_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define weak_odr dso_local void @weak_odr_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

; ODR definitions that are not dso_local.
define linkonce_odr dso_preemptable void @preemptable_linkonce_odr_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define weak_odr dso_preemptable void @preemptable_weak_odr_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define available_externally dso_local void @avail_ext_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define dso_local void @nobuiltin_callee(ptr %p) nobuiltin {
  store i32 0, ptr %p, align 4
  ret void
}

define internal void @internal_nobuiltin_callee(ptr %p) nobuiltin {
  store i32 0, ptr %p, align 4
  ret void
}

define private void @private_nobuiltin_callee(ptr %p) nobuiltin {
  store i32 0, ptr %p, align 4
  ret void
}

define dso_preemptable void @preemptable_nobuiltin_callee(ptr %p) nobuiltin {
  store i32 0, ptr %p, align 4
  ret void
}

define weak dso_local void @weak_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define linkonce dso_local void @linkonce_callee(ptr %p) {
  store i32 0, ptr %p, align 4
  ret void
}

define dso_local void @noipa_callee(ptr %p) noipa {
  store i32 0, ptr %p, align 4
  ret void
}

; Recursive callees test args uses (parameter access summary propagation).
; CHECK-LABEL: @preemptable_rec
; CHECK-NEXT: args uses:
; NOSI-NEXT: p[]: [0,4), @preemptable_rec(arg0, [0,1))
; SI-NEXT: p[]: full-set, @preemptable_rec(arg0, [0,1))
define dso_preemptable void @preemptable_rec(ptr %p, i1 %c) {
  br i1 %c, label %rec, label %done
rec:
  call void @preemptable_rec(ptr %p, i1 false)
  ret void
done:
  store i32 0, ptr %p, align 4
  ret void
}

; CHECK-LABEL: @linkonce_odr_rec
; CHECK-NEXT: args uses:
; NOEXACT-NEXT: p[]: [0,4), @linkonce_odr_rec(arg0, [0,1))
; EXACT-NEXT: p[]: full-set, @linkonce_odr_rec(arg0, [0,1))
define linkonce_odr dso_local void @linkonce_odr_rec(ptr %p, i1 %c) {
  br i1 %c, label %rec, label %done
rec:
  call void @linkonce_odr_rec(ptr %p, i1 false)
  ret void
done:
  store i32 0, ptr %p, align 4
  ret void
}

@preemptable_alias = dso_preemptable alias void (ptr), ptr @local_callee
@local_alias_to_preemptable = dso_local alias void (ptr), ptr @preemptable_callee
@linkonce_odr_alias = linkonce_odr dso_local alias void (ptr), ptr @local_callee
@weak_odr_alias = weak_odr dso_local alias void (ptr), ptr @local_callee
@avail_ext_alias = available_externally dso_local alias void (ptr), ptr @avail_ext_callee
@local_alias_to_odr = dso_local alias void (ptr), ptr @linkonce_odr_callee
@local_alias_to_weak_odr = dso_local alias void (ptr), ptr @weak_odr_callee
@preemptable_alias_to_odr = dso_preemptable alias void (ptr), ptr @linkonce_odr_callee
@local_alias_to_nobuiltin = dso_local alias void (ptr), ptr @nobuiltin_callee

; CHECK-LABEL: @caller
; CHECK-NEXT: args uses:
; CHECK-NEXT: allocas uses:
; CHECK-NEXT: a_local[4]: [0,4), @local_callee(arg0, [0,1))
; NOSI-NEXT: a_preemptable[4]: [0,4), @preemptable_callee(arg0, [0,1))
; SI-NEXT: a_preemptable[4]: full-set, @preemptable_callee(arg0, [0,1))
; NOEXACT-NEXT: a_linkonce_odr[4]: [0,4), @linkonce_odr_callee(arg0, [0,1))
; EXACT-NEXT: a_linkonce_odr[4]: full-set, @linkonce_odr_callee(arg0, [0,1))
; NOEXACT-NEXT: a_weak_odr[4]: [0,4), @weak_odr_callee(arg0, [0,1))
; EXACT-NEXT: a_weak_odr[4]: full-set, @weak_odr_callee(arg0, [0,1))
; DEFAULT-NEXT: a_preemptable_linkonce_odr[4]: [0,4), @preemptable_linkonce_odr_callee(arg0, [0,1))
; SI-OR-EXACT-NEXT: a_preemptable_linkonce_odr[4]: full-set, @preemptable_linkonce_odr_callee(arg0, [0,1))
; DEFAULT-NEXT: a_preemptable_weak_odr[4]: [0,4), @preemptable_weak_odr_callee(arg0, [0,1))
; SI-OR-EXACT-NEXT: a_preemptable_weak_odr[4]: full-set, @preemptable_weak_odr_callee(arg0, [0,1))
; NOEXACT-NEXT: a_avail_ext[4]: [0,4), @avail_ext_callee(arg0, [0,1))
; EXACT-NEXT: a_avail_ext[4]: full-set, @avail_ext_callee(arg0, [0,1))
; NOEXACT-NEXT: a_nobuiltin[4]: [0,4), @nobuiltin_callee(arg0, [0,1))
; EXACT-NEXT: a_nobuiltin[4]: full-set, @nobuiltin_callee(arg0, [0,1))
; NOEXACT-NEXT: a_internal_nobuiltin[4]: [0,4), @internal_nobuiltin_callee(arg0, [0,1))
; EXACT-NEXT: a_internal_nobuiltin[4]: full-set, @internal_nobuiltin_callee(arg0, [0,1))
; NOEXACT-NEXT: a_private_nobuiltin[4]: [0,4), @private_nobuiltin_callee(arg0, [0,1))
; EXACT-NEXT: a_private_nobuiltin[4]: full-set, @private_nobuiltin_callee(arg0, [0,1))
; DEFAULT-NEXT: a_preemptable_nobuiltin[4]: [0,4), @preemptable_nobuiltin_callee(arg0, [0,1))
; SI-OR-EXACT-NEXT: a_preemptable_nobuiltin[4]: full-set, @preemptable_nobuiltin_callee(arg0, [0,1))
; CHECK-NEXT: a_weak[4]: full-set, @weak_callee(arg0, [0,1))
; CHECK-NEXT: a_linkonce[4]: full-set, @linkonce_callee(arg0, [0,1))
; CHECK-NEXT: a_noipa[4]: full-set, @noipa_callee(arg0, [0,1))
; NOSI-NEXT: a_preemptable_rec[4]: [0,4), @preemptable_rec(arg0, [0,1))
; SI-NEXT: a_preemptable_rec[4]: full-set, @preemptable_rec(arg0, [0,1))
; NOEXACT-NEXT: a_linkonce_odr_rec[4]: [0,4), @linkonce_odr_rec(arg0, [0,1))
; EXACT-NEXT: a_linkonce_odr_rec[4]: full-set, @linkonce_odr_rec(arg0, [0,1))
; NOSI-NEXT: a_preemptable_alias[4]: [0,4), @preemptable_alias(arg0, [0,1))
; SI-NEXT: a_preemptable_alias[4]: full-set, @preemptable_alias(arg0, [0,1))
; NOSI-NEXT: a_local_alias_to_preemptable[4]: [0,4), @local_alias_to_preemptable(arg0, [0,1))
; SI-NEXT: a_local_alias_to_preemptable[4]: full-set, @local_alias_to_preemptable(arg0, [0,1))
; NOEXACT-NEXT: a_linkonce_odr_alias[4]: [0,4), @linkonce_odr_alias(arg0, [0,1))
; EXACT-NEXT: a_linkonce_odr_alias[4]: full-set, @linkonce_odr_alias(arg0, [0,1))
; NOEXACT-NEXT: a_weak_odr_alias[4]: [0,4), @weak_odr_alias(arg0, [0,1))
; EXACT-NEXT: a_weak_odr_alias[4]: full-set, @weak_odr_alias(arg0, [0,1))
; NOEXACT-NEXT: a_avail_ext_alias[4]: [0,4), @avail_ext_alias(arg0, [0,1))
; EXACT-NEXT: a_avail_ext_alias[4]: full-set, @avail_ext_alias(arg0, [0,1))
; NOEXACT-NEXT: a_local_alias_to_odr[4]: [0,4), @local_alias_to_odr(arg0, [0,1))
; EXACT-NEXT: a_local_alias_to_odr[4]: full-set, @local_alias_to_odr(arg0, [0,1))
; NOEXACT-NEXT: a_local_alias_to_weak_odr[4]: [0,4), @local_alias_to_weak_odr(arg0, [0,1))
; EXACT-NEXT: a_local_alias_to_weak_odr[4]: full-set, @local_alias_to_weak_odr(arg0, [0,1))
; DEFAULT-NEXT: a_preemptable_alias_to_odr[4]: [0,4), @preemptable_alias_to_odr(arg0, [0,1))
; SI-OR-EXACT-NEXT: a_preemptable_alias_to_odr[4]: full-set, @preemptable_alias_to_odr(arg0, [0,1))
; NOEXACT-NEXT: a_local_alias_to_nobuiltin[4]: [0,4), @local_alias_to_nobuiltin(arg0, [0,1))
; EXACT-NEXT: a_local_alias_to_nobuiltin[4]: full-set, @local_alias_to_nobuiltin(arg0, [0,1))
define dso_local void @caller() {
  %a_local = alloca i32, align 4
  %a_preemptable = alloca i32, align 4
  %a_linkonce_odr = alloca i32, align 4
  %a_weak_odr = alloca i32, align 4
  %a_preemptable_linkonce_odr = alloca i32, align 4
  %a_preemptable_weak_odr = alloca i32, align 4
  %a_avail_ext = alloca i32, align 4
  %a_nobuiltin = alloca i32, align 4
  %a_internal_nobuiltin = alloca i32, align 4
  %a_private_nobuiltin = alloca i32, align 4
  %a_preemptable_nobuiltin = alloca i32, align 4
  %a_weak = alloca i32, align 4
  %a_linkonce = alloca i32, align 4
  %a_noipa = alloca i32, align 4
  %a_preemptable_rec = alloca i32, align 4
  %a_linkonce_odr_rec = alloca i32, align 4
  %a_preemptable_alias = alloca i32, align 4
  %a_local_alias_to_preemptable = alloca i32, align 4
  %a_linkonce_odr_alias = alloca i32, align 4
  %a_weak_odr_alias = alloca i32, align 4
  %a_avail_ext_alias = alloca i32, align 4
  %a_local_alias_to_odr = alloca i32, align 4
  %a_local_alias_to_weak_odr = alloca i32, align 4
  %a_preemptable_alias_to_odr = alloca i32, align 4
  %a_local_alias_to_nobuiltin = alloca i32, align 4
  call void @local_callee(ptr %a_local)
  call void @preemptable_callee(ptr %a_preemptable)
  call void @linkonce_odr_callee(ptr %a_linkonce_odr)
  call void @weak_odr_callee(ptr %a_weak_odr)
  call void @preemptable_linkonce_odr_callee(ptr %a_preemptable_linkonce_odr)
  call void @preemptable_weak_odr_callee(ptr %a_preemptable_weak_odr)
  call void @avail_ext_callee(ptr %a_avail_ext)
  call void @nobuiltin_callee(ptr %a_nobuiltin)
  call void @internal_nobuiltin_callee(ptr %a_internal_nobuiltin)
  call void @private_nobuiltin_callee(ptr %a_private_nobuiltin)
  call void @preemptable_nobuiltin_callee(ptr %a_preemptable_nobuiltin)
  call void @weak_callee(ptr %a_weak)
  call void @linkonce_callee(ptr %a_linkonce)
  call void @noipa_callee(ptr %a_noipa)
  call void @preemptable_rec(ptr %a_preemptable_rec, i1 true)
  call void @linkonce_odr_rec(ptr %a_linkonce_odr_rec, i1 true)
  call void @preemptable_alias(ptr %a_preemptable_alias)
  call void @local_alias_to_preemptable(ptr %a_local_alias_to_preemptable)
  call void @linkonce_odr_alias(ptr %a_linkonce_odr_alias)
  call void @weak_odr_alias(ptr %a_weak_odr_alias)
  call void @avail_ext_alias(ptr %a_avail_ext_alias)
  call void @local_alias_to_odr(ptr %a_local_alias_to_odr)
  call void @local_alias_to_weak_odr(ptr %a_local_alias_to_weak_odr)
  call void @preemptable_alias_to_odr(ptr %a_preemptable_alias_to_odr)
  call void @local_alias_to_nobuiltin(ptr %a_local_alias_to_nobuiltin)
  ret void
}
