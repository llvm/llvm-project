; RUN: llc -mtriple=arm64-apple-macosx -o - %s | FileCheck %s

; The frame record must stay together: FP at the lower address with LR
; directly above it, and FP must never be paired with any other register.
;
; preserve_all makes x9-x15 and q8-q31 callee-saved, which can push the
; callee-save area past 63 * 8 bytes. The frame record sits at the top of
; that area on Darwin, so the LDP/STP immediate for the LR/FP pair goes out
; of range and the pair cannot be formed. FP then starts the next group and
; must not absorb the register that follows it.

define preserve_allcc void @big_callee_save_area() #0 {
; CHECK-LABEL: _big_callee_save_area:
; CHECK:         stp x29, x30, [sp, #504]
; CHECK:         add x29, sp, #504
; CHECK-NOT:     stp x29, x{{[0-9]+}},
; CHECK-NOT:     ldp x29, x{{[0-9]+}},
entry:
  call void asm sideeffect "", "~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x19},~{x20},~{x21},~{x22},~{x23},~{x24},~{q8},~{q9},~{q10},~{q11},~{q12},~{q13},~{q14},~{q15},~{q16},~{q17},~{q18},~{q19},~{q20},~{q21},~{q22},~{q23},~{q24},~{q25},~{q26},~{q27},~{q28},~{q29},~{q30},~{q31}"()
  ret void
}

; A callee-save area small enough for the pair to form is unchanged: the
; frame record is still a single stp, and so are the other pairs.

define preserve_allcc void @small_callee_save_area() #0 {
; CHECK-LABEL: _small_callee_save_area:
; CHECK:         stp x29, x30, [sp, #16]
; CHECK:         add x29, sp, #16
entry:
  call void asm sideeffect "", "~{x9},~{x10}"()
  ret void
}

attributes #0 = { "frame-pointer"="all" }
