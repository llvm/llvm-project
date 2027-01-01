; RUN: llc -mtriple=aarch64-linux-gnu -o - %s | FileCheck %s

; X19 is the frame base pointer register. A function that needs a base pointer
; holds it in X19 for the whole function, and X19 is reserved there, so it has
; no live range and nothing spills it around a call. preserve_none preserves no
; general register, so a preserve_none callee must not use X19 at all --
; otherwise it destroys its caller's base pointer. CC_AArch64_Preserve_None
; already refuses to pass arguments in X19 for the same reason.

@g = external global [24 x i64]

; CHECK-LABEL: pn_callee:
; CHECK-NOT: x19
; CHECK-NOT: w19
; CHECK: ret
define preserve_nonecc i64 @pn_callee() {
entry:
  %v0 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 0), align 8
  %v1 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 1), align 8
  %v2 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 2), align 8
  %v3 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 3), align 8
  %v4 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 4), align 8
  %v5 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 5), align 8
  %v6 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 6), align 8
  %v7 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 7), align 8
  %v8 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 8), align 8
  %v9 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 9), align 8
  %v10 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 10), align 8
  %v11 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 11), align 8
  %v12 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 12), align 8
  %v13 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 13), align 8
  %v14 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 14), align 8
  %v15 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 15), align 8
  %v16 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 16), align 8
  %v17 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 17), align 8
  %v18 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 18), align 8
  %v19 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 19), align 8
  %v20 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 20), align 8
  %v21 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 21), align 8
  %v22 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 22), align 8
  %v23 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 23), align 8
  call void asm sideeffect "", "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i64 %v0, i64 %v1, i64 %v2, i64 %v3, i64 %v4, i64 %v5, i64 %v6, i64 %v7, i64 %v8, i64 %v9, i64 %v10, i64 %v11, i64 %v12, i64 %v13, i64 %v14, i64 %v15, i64 %v16, i64 %v17, i64 %v18, i64 %v19, i64 %v20, i64 %v21, i64 %v22, i64 %v23)
  ret i64 %v0
}

; The control: the same body under the platform convention does use X19,
; where it is callee-saved and the prologue brackets it. Without this the
; CHECK-NOT above could pass because X19 was never a candidate.

; CHECK-LABEL: c_callee:
; CHECK: x19
define i64 @c_callee() {
entry:
  %v0 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 0), align 8
  %v1 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 1), align 8
  %v2 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 2), align 8
  %v3 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 3), align 8
  %v4 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 4), align 8
  %v5 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 5), align 8
  %v6 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 6), align 8
  %v7 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 7), align 8
  %v8 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 8), align 8
  %v9 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 9), align 8
  %v10 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 10), align 8
  %v11 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 11), align 8
  %v12 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 12), align 8
  %v13 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 13), align 8
  %v14 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 14), align 8
  %v15 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 15), align 8
  %v16 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 16), align 8
  %v17 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 17), align 8
  %v18 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 18), align 8
  %v19 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 19), align 8
  %v20 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 20), align 8
  %v21 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 21), align 8
  %v22 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 22), align 8
  %v23 = load volatile i64, ptr getelementptr inbounds ([24 x i64], ptr @g, i64 0, i64 23), align 8
  call void asm sideeffect "", "r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r"(i64 %v0, i64 %v1, i64 %v2, i64 %v3, i64 %v4, i64 %v5, i64 %v6, i64 %v7, i64 %v8, i64 %v9, i64 %v10, i64 %v11, i64 %v12, i64 %v13, i64 %v14, i64 %v15, i64 %v16, i64 %v17, i64 %v18, i64 %v19, i64 %v20, i64 %v21, i64 %v22, i64 %v23)
  ret i64 %v0
}
