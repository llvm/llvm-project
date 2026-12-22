; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; Without nnan, dfmin/dfmax must not be used: the select must return the
; first operand when either input is NaN (ordered comparisons return false
; for NaN), but dfmin/dfmax return the non-NaN operand instead.

; CHECK-LABEL: df_min_olt_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_min_olt_no_nnan(double %x, double %y) #0 {
  %t = fcmp olt double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_min_ole_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_min_ole_no_nnan(double %x, double %y) #0 {
  %t = fcmp ole double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_max_ogt_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_max_ogt_no_nnan(double %x, double %y) #0 {
  %t = fcmp ogt double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_max_oge_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_max_oge_no_nnan(double %x, double %y) #0 {
  %t = fcmp oge double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_max_olt_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_max_olt_no_nnan(double %x, double %y) #0 {
  %t = fcmp olt double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; CHECK-LABEL: df_max_ole_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_max_ole_no_nnan(double %x, double %y) #0 {
  %t = fcmp ole double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; CHECK-LABEL: df_min_ogt_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_min_ogt_no_nnan(double %x, double %y) #0 {
  %t = fcmp ogt double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; CHECK-LABEL: df_min_oge_no_nnan:
; CHECK-NOT: dfmin
; CHECK-NOT: dfmax
define double @df_min_oge_no_nnan(double %x, double %y) #0 {
  %t = fcmp oge double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; With nnan, dfmin/dfmax are safe to use.

; CHECK-LABEL: df_min_olt_nnan:
; CHECK: dfmin
define double @df_min_olt_nnan(double %x, double %y) #0 {
  %t = fcmp nnan olt double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_min_ole_nnan:
; CHECK: dfmin
define double @df_min_ole_nnan(double %x, double %y) #0 {
  %t = fcmp nnan ole double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_max_ogt_nnan:
; CHECK: dfmax
define double @df_max_ogt_nnan(double %x, double %y) #0 {
  %t = fcmp nnan ogt double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_max_oge_nnan:
; CHECK: dfmax
define double @df_max_oge_nnan(double %x, double %y) #0 {
  %t = fcmp nnan oge double %x, %y
  %u = select i1 %t, double %x, double %y
  ret double %u
}

; CHECK-LABEL: df_max_olt_nnan:
; CHECK: dfmax
define double @df_max_olt_nnan(double %x, double %y) #0 {
  %t = fcmp nnan olt double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; CHECK-LABEL: df_max_ole_nnan:
; CHECK: dfmax
define double @df_max_ole_nnan(double %x, double %y) #0 {
  %t = fcmp nnan ole double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; CHECK-LABEL: df_min_ogt_nnan:
; CHECK: dfmin
define double @df_min_ogt_nnan(double %x, double %y) #0 {
  %t = fcmp nnan ogt double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

; CHECK-LABEL: df_min_oge_nnan:
; CHECK: dfmin
define double @df_min_oge_nnan(double %x, double %y) #0 {
  %t = fcmp nnan oge double %x, %y
  %u = select i1 %t, double %y, double %x
  ret double %u
}

attributes #0 = { nounwind "target-cpu"="hexagonv71" }
