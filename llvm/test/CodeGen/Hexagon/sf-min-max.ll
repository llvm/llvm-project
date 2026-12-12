; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; Without nnan, sfmin/sfmax must not be used: the select must return the
; first operand when either input is NaN (ordered comparisons return false
; for NaN), but sfmin/sfmax return the non-NaN operand instead.

; CHECK-LABEL: sf_min_olt_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_min_olt_no_nnan(float %x, float %y) #0 {
  %t = fcmp olt float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_min_ole_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_min_ole_no_nnan(float %x, float %y) #0 {
  %t = fcmp ole float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_max_ogt_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_max_ogt_no_nnan(float %x, float %y) #0 {
  %t = fcmp ogt float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_max_oge_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_max_oge_no_nnan(float %x, float %y) #0 {
  %t = fcmp oge float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_max_olt_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_max_olt_no_nnan(float %x, float %y) #0 {
  %t = fcmp olt float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; CHECK-LABEL: sf_max_ole_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_max_ole_no_nnan(float %x, float %y) #0 {
  %t = fcmp ole float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; CHECK-LABEL: sf_min_ogt_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_min_ogt_no_nnan(float %x, float %y) #0 {
  %t = fcmp ogt float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; CHECK-LABEL: sf_min_oge_no_nnan:
; CHECK-NOT: sfmin
; CHECK-NOT: sfmax
define float @sf_min_oge_no_nnan(float %x, float %y) #0 {
  %t = fcmp oge float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; With nnan, sfmin/sfmax are safe to use.

; CHECK-LABEL: sf_min_olt_nnan:
; CHECK: sfmin
define float @sf_min_olt_nnan(float %x, float %y) #0 {
  %t = fcmp nnan olt float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_min_ole_nnan:
; CHECK: sfmin
define float @sf_min_ole_nnan(float %x, float %y) #0 {
  %t = fcmp nnan ole float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_max_ogt_nnan:
; CHECK: sfmax
define float @sf_max_ogt_nnan(float %x, float %y) #0 {
  %t = fcmp nnan ogt float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_max_oge_nnan:
; CHECK: sfmax
define float @sf_max_oge_nnan(float %x, float %y) #0 {
  %t = fcmp nnan oge float %x, %y
  %u = select i1 %t, float %x, float %y
  ret float %u
}

; CHECK-LABEL: sf_max_olt_nnan:
; CHECK: sfmax
define float @sf_max_olt_nnan(float %x, float %y) #0 {
  %t = fcmp nnan olt float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; CHECK-LABEL: sf_max_ole_nnan:
; CHECK: sfmax
define float @sf_max_ole_nnan(float %x, float %y) #0 {
  %t = fcmp nnan ole float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; CHECK-LABEL: sf_min_ogt_nnan:
; CHECK: sfmin
define float @sf_min_ogt_nnan(float %x, float %y) #0 {
  %t = fcmp nnan ogt float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

; CHECK-LABEL: sf_min_oge_nnan:
; CHECK: sfmin
define float @sf_min_oge_nnan(float %x, float %y) #0 {
  %t = fcmp nnan oge float %x, %y
  %u = select i1 %t, float %y, float %x
  ret float %u
}

attributes #0 = { nounwind "target-cpu"="hexagonv75" }
