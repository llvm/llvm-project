! Test that NaN constants created with TRANSFER have their entire bit pattern
! preserved in lowering.
! RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s

subroutine test_nan_constants(x4, x8)
  real(4) :: x4
  real(8) :: x8
  x8 = transfer(int(z'7FF1111111111111', 8), x8) ! signaling NaN with payload
  x8 = transfer(int(z'FFF8000000000000', 8), x8) ! negative quiet NaN
  x8 = transfer(int(z'FFF4000000000000', 8), x8) ! negative signaling NaN
  x4 = transfer(int(z'7FA11111', 4), x4) ! signaling NaN with payload
end subroutine

module nan_constant_bits
  real(8) :: var(3) = transfer([int(z'7FF1111111111111', 8), &
                                int(z'FFF8000000000000', 8), &
                                int(z'3FF0000000000000', 8)], [1._8])
  real(8) :: splat(4) = transfer(int(z'FFF4000000000000', 8), 1._8)
end module

subroutine test_nan_other_kinds(x2, x3)
  real(2) :: x2
  real(3) :: x3
  x2 = transfer(int(z'FC01', 2), x2) ! negative signaling NaN with payload
  x3 = transfer(int(z'FF81', 2), x3) ! negative signaling NaN with payload
end subroutine

module nan_complex_bits
  real(8), parameter :: s = transfer(int(z'FFF0000000000001', 8), 0._8)
  ! The two elements differ only in the sign of the imaginary part.
  complex(8) :: pair(2) = [cmplx(0._8, s, 8), cmplx(0._8, -s, 8)]
end module

! CHECK-LABEL:  func.func @_QPtest_nan_constants(
! CHECK:          %{{.*}} = arith.constant 0x7FF1111111111111 : f64
! CHECK:          %{{.*}} = arith.constant 0xFFF8000000000000 : f64
! CHECK:          %{{.*}} = arith.constant 0xFFF4000000000000 : f64
! CHECK:          %{{.*}} = arith.constant 0x7FA11111 : f32

! CHECK-LABEL:  func.func @_QPtest_nan_other_kinds(
! CHECK:          %{{.*}} = arith.constant 0xFC01 : f16
! CHECK:          %{{.*}} = arith.constant 0xFF81 : bf16

! CHECK-DAG:    fir.global @_QMnan_constant_bitsEvar(dense<[0x7FF1111111111111, 0xFFF8000000000000, 1.000000e+00]> : tensor<3xf64>)
! CHECK-DAG:    fir.global @_QMnan_constant_bitsEsplat(dense<0xFFF4000000000000> : tensor<4xf64>)
! CHECK-DAG:    fir.global @_QMnan_complex_bitsEpair(dense<[(0.000000e+00,0xFFF0000000000001), (0.000000e+00,0x7FF0000000000001)]> : tensor<2xcomplex<f64>>)
