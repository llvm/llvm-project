; RUN: llc < %s -mtriple=aarch64-linux-gnu -mcpu=a64fx | FileCheck %s
; RUN: llc < %s -mtriple=aarch64-linux-gnu -mattr=+aggressive-fma | FileCheck %s
; RUN: llc < %s -mtriple=aarch64-linux-gnu -mcpu=neoverse-v2 | FileCheck %s

; There is no benefit to folding fsub (fmul x, y), (fmul x, y) into an FMA even
; when the target enables aggressive FMA fusion: the fmul is still needed as the
; addend, so the fold only adds latency and register pressure, and it turns an
; exact 0.0 into the rounding error of the product.

define float @fsub_same_fmul(float %a, float %b) {
; CHECK-LABEL: fsub_same_fmul:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmul s0, s0, s1
; CHECK-NEXT:    fsub s0, s0, s0
; CHECK-NEXT:    ret
  %m = fmul contract float %a, %b
  %r = fsub contract float %m, %m
  ret float %r
}

define double @fsub_same_fmul_f64(double %a, double %b) {
; CHECK-LABEL: fsub_same_fmul_f64:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmul d0, d0, d1
; CHECK-NEXT:    fsub d0, d0, d0
; CHECK-NEXT:    ret
  %m = fmul contract double %a, %b
  %r = fsub contract double %m, %m
  ret double %r
}
