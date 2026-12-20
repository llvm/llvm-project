; RUN: llc -mtriple=thumbv7-windows-itanium -mcpu=cortex-a9 -o - %s \
; RUN:   | FileCheck %s -check-prefix CHECK-WIN
; RUN: llc -mtriple=thumbv7-unknown-uefi -mcpu=cortex-a9 -mattr=+neon -float-abi=hard -o - %s \
; RUN:   | FileCheck %s -check-prefix CHECK-WIN
; RUN: llc -mtriple=thumbv7-unknown-uefi -mcpu=cortex-a9 -mattr=+neon -o - %s \
; RUN:   | FileCheck %s -check-prefix CHECK-UEFI-SOFTABI
; RUN: llc -mtriple=thumbv7-unknown-uefi -mcpu=cortex-a9 -o - %s \
; RUN:   | FileCheck %s -check-prefix CHECK-UEFI-SOFT

; RUN: llc -mtriple=thumbv7-windows-gnu -mcpu=cortex-a9 -o - %s \
; RUN:   | FileCheck %s -check-prefix CHECK-GNU

define float @function(float %f, float %g) nounwind {
entry:
  %h = fadd float %f, %g
  ret float %h
}

; CHECK-WIN: vadd.f32 s0, s0, s1

; CHECK-GNU: vadd.f32 s0, s0, s1

; CHECK-UEFI-SOFTABI: vmov s0, r1
; CHECK-UEFI-SOFTABI: vmov s2, r0
; CHECK-UEFI-SOFTABI: vadd.f32 s0, s2, s0
; CHECK-UEFI-SOFTABI: vmov r0, s0

; CHECK-UEFI-SOFT-NOT: vadd
; CHECK-UEFI-SOFT-NOT: vmov
; CHECK-UEFI-SOFT: bl __addsf3
