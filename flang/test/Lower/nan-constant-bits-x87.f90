! Test that x87 extended precision NaN constants created with TRANSFER have
! their entire bit pattern preserved in lowering.
! REQUIRES: x86-registered-target
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-hlfir %s -o - | FileCheck %s

subroutine test_nan_kind10(x10)
  real(10) :: x10
  x10 = transfer(int(z'7FFF8000000000000001', 16), x10) ! signaling NaN with payload
end subroutine

! CHECK-LABEL:  func.func @_QPtest_nan_kind10(
! CHECK:          %{{.*}} = arith.constant 0x7FFF8000000000000001 : f80
