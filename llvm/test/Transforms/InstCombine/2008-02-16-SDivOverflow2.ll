; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; PR2048

; CHECK-LABEL: define{{.*}} @i(
; CHECK: sdiv i8 %a, 9
define i8 @i(i8 %a) {
  %tmp1 = sdiv i8 %a, -3
  %tmp2 = sdiv i8 %tmp1, -3
  ret i8 %tmp2
}

