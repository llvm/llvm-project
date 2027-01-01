! Test that IEEE quad precision NaN constants created with TRANSFER have their
! entire bit pattern preserved in lowering.
! REQUIRES: flang-supports-f128-math
! RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s

subroutine test_nan_kind16(x16)
  real(16) :: x16
  x16 = transfer(int(z'FFFF0000000000010000000000000023', 16), x16) ! negative signaling NaN with payload
end subroutine

! CHECK-LABEL:  func.func @_QPtest_nan_kind16(
! CHECK:          %{{.*}} = arith.constant 0xFFFF0000000000010000000000000023 : f128
