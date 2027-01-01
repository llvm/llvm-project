! Test that x87 extended precision NaN constants have their entire bit pattern
! preserved in lowering.
! REQUIRES: x86-registered-target
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-hlfir %s -o - | FileCheck %s

subroutine test_nan_kind10(x10)
  real(10) :: x10

  ! Use REAL(boz, 10), which takes the BOZ digits as the bit pattern of the
  ! result. The other nan-constant-bits tests use TRANSFER between types of
  ! the same size. Folding TRANSFER here would copy host bytes from the
  ! 128-bit INTEGER(16) into a result with only 80 value bits, so the bit
  ! pattern would depend on host byte order.
  x10 = real(z'7FFF8000000000000001', 10) ! signaling NaN with payload
end subroutine

! CHECK-LABEL:  func.func @_QPtest_nan_kind10(
! CHECK:          %{{.*}} = arith.constant 0x7FFF8000000000000001 : f80
