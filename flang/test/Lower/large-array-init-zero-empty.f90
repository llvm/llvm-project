! RUN: bbc -emit-hlfir -o - %s | FileCheck %s
! Regression tests for https://github.com/llvm/llvm-project/issues/153197

! Large integer array with DATA initialization emits a single fir.dense_const_array.
block data bd_int
  integer i(55000)
  common /b/ i
  data (i(j), j = 1, 2) / 7, 77 /
end block data
! CHECK-LABEL: fir.global @b_
! CHECK:         %[[T0:.*]] = fir.zero_bits tuple<!fir.array<55000xi32>>
! CHECK-NEXT:    %[[A:.*]] = fir.dense_const_array dense<{{.*}}> : tensor<55000xi32> : <55000xi32>
! CHECK-NOT:     fir.insert_on_range
! CHECK:         %[[T1:.*]] = fir.insert_value %[[T0]], %[[A]], [0 : index]
! CHECK-NEXT:    fir.has_value %[[T1]] : tuple<!fir.array<55000xi32>>

! Negative zero (-0.0) in a REAL array is preserved in fir.dense_const_array.
block data bd_real
  real r(4)
  common /rb/ r
  data (r(j), j = 1, 3) / -0.0, 0.0, -0.0 /
end block data
! CHECK-LABEL: fir.global @rb_
! CHECK:         %[[RT0:.*]] = fir.zero_bits tuple<!fir.array<4xf32>>
! CHECK-NEXT:    %[[R:.*]] = fir.dense_const_array dense<[-0.000000e+00, 0.000000e+00, -0.000000e+00, 0.000000e+00]> : tensor<4xf32> : <4xf32>
! CHECK-NOT:     fir.insert_on_range
! CHECK:         %[[RT1:.*]] = fir.insert_value %[[RT0]], %[[R]], [0 : index]
! CHECK-NEXT:    fir.has_value %[[RT1]] : tuple<!fir.array<4xf32>>

! Empty derived-type array constant needs no element insertions.
program main
  implicit none
  integer(2), parameter :: I2Max = 32767
  integer(2), parameter :: I2Min = -32768
  type :: DT0
  end type
  integer, target :: I
  type(DT0), target :: I1Arr(I2Min:I2Max) = (/(DT0(), I = I2Min, I2Max)/)
end program
! CHECK-LABEL: fir.global internal @_QFEi1arr
! CHECK-NEXT:    %[[UNDEF:.*]] = fir.undefined !fir.array<65536x!fir.type<_QFTdt0>>
! CHECK-NOT:     fir.insert_value
! CHECK-NOT:     fir.insert_on_range
! CHECK:         fir.has_value %[[UNDEF]] : !fir.array<65536x!fir.type<_QFTdt0>>
