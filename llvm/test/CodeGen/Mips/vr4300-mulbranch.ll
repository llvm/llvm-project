; RUN: llc -mtriple=mips -mfix4300 -verify-machineinstrs < %s | FileCheck %s

; A branch after an FP multiplication separates it from any multiplication at
; the branch target, so no nop is needed. The multiplication must stay out of
; the delay slot, where the next instruction would be at the target.

; Function Attrs: nounwind
define dso_local void @fun_s(float %a) local_unnamed_addr #0 {
entry:
; CHECK-LABEL: fun_s
; CHECK: mul.s
; CHECK-NEXT: jal foo_s
; CHECK-NEXT: nop
  %mul = fmul float %a, %a
  tail call void @foo_s(float %mul) #2
  ret void
}

declare dso_local void @foo_s(float) local_unnamed_addr #1

; Function Attrs: nounwind
define dso_local void @fun_d(double %a) local_unnamed_addr #0 {
entry:
; CHECK-LABEL: fun_d
; CHECK: mul.d
; CHECK-NEXT: jal foo_d
; CHECK-NEXT: nop
  %mul = fmul double %a, %a
  tail call void @foo_d(double %mul) #2
  ret void
}

declare dso_local void @foo_d(double) local_unnamed_addr #1

; The mul stays out of the return's delay slot, where the next instruction
; would be the one after the caller's call.
define dso_local float @fun_return(float %a) {
entry:
; CHECK-LABEL: fun_return
; CHECK: mul.s
; CHECK-NEXT: jr $ra
; CHECK-NEXT: nop
  %m = fmul float %a, %a
  ret float %m
}
