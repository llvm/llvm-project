; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; CHECK-NOT: mul

; CHECK-LABEL: define{{.*}} @f(
; CHECK-NOT: mul
define <2 x i8> @f(<2 x i8> %x) {
  %A = mul <2 x i8> %x, <i8 1, i8 1>
  ret <2 x i8> %A
}

; CHECK-LABEL: define{{.*}} @g(
; CHECK-NOT: mul
define <2 x i8> @g(<2 x i8> %x) {
  %A = mul <2 x i8> %x, <i8 -1, i8 -1>
  ret <2 x i8> %A
}
