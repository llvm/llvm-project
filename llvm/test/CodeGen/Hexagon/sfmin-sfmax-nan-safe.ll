; RUN: llc -mtriple=hexagon < %s | FileCheck %s
;
; Verify that sfmin/sfmax are not used for fcmp+select without nnan.
; sfmin/sfmax implement minNum-style NaN handling (return the non-NaN
; operand), but the IEEE-strict select must return the first operand
; when either input is NaN (ordered comparisons return false for NaN).

; CHECK-LABEL: pmin:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @pmin(float %a, float %b) #0 {
  %cmp = fcmp olt float %b, %a
  %sel = select i1 %cmp, float %b, float %a
  ret float %sel
}

; CHECK-LABEL: pmax:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @pmax(float %a, float %b) #0 {
  %cmp = fcmp olt float %a, %b
  %sel = select i1 %cmp, float %b, float %a
  ret float %sel
}

; With nnan, sfmin/sfmax are correct.

; CHECK-LABEL: pmin_nnan:
; CHECK: sfmin
define float @pmin_nnan(float %a, float %b) #0 {
  %cmp = fcmp nnan olt float %b, %a
  %sel = select i1 %cmp, float %b, float %a
  ret float %sel
}

; CHECK-LABEL: pmax_nnan:
; CHECK: sfmax
define float @pmax_nnan(float %a, float %b) #0 {
  %cmp = fcmp nnan olt float %a, %b
  %sel = select i1 %cmp, float %b, float %a
  ret float %sel
}

attributes #0 = { nounwind "target-cpu"="hexagonv75" }
