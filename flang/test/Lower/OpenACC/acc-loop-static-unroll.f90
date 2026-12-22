! Test lowering of the static and unroll arguments of the VECTOR clause and of
! the unroll argument of the SEQ clause.

! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s

subroutine vector_static(a, n)
  integer :: i, n
  real :: a(n)
  !$acc parallel loop vector(static:2)
  do i = 1, n
    a(i) = i
  end do
end subroutine

! CHECK-LABEL: func.func @_QPvector_static(
! CHECK:         acc.loop combined(parallel) vector
! CHECK:         }{{.*}} vectorStatic([2]) vectorStaticDeviceType([#acc.device_type<none>])

subroutine vector_unroll(a, n)
  integer :: i, n
  real :: a(n)
  !$acc parallel loop vector(unroll:*) device_type(nvidia) vector(unroll:4)
  do i = 1, n
    a(i) = i
  end do
end subroutine

! CHECK-LABEL: func.func @_QPvector_unroll(
! CHECK:         acc.loop combined(parallel) vector
! CHECK:         }{{.*}} vectorUnroll([-1, 4]) vectorUnrollDeviceType([#acc.device_type<none>, #acc.device_type<nvidia>])

subroutine vector_length_unroll(a, n)
  integer :: i, n
  real :: a(n)
  !$acc kernels loop vector(length:64, unroll:2)
  do i = 1, n
    a(i) = i
  end do
end subroutine

! CHECK-LABEL: func.func @_QPvector_length_unroll(
! CHECK:         acc.loop combined(kernels) vector(%{{.*}} : i32)
! CHECK:         }{{.*}} vectorUnroll([2]) vectorUnrollDeviceType([#acc.device_type<none>])

subroutine seq_unroll(a, n)
  integer :: i, n
  real :: a(n)
  !$acc parallel loop seq(unroll:4)
  do i = 1, n
    a(i) = i
  end do
end subroutine

! CHECK-LABEL: func.func @_QPseq_unroll(
! CHECK:         acc.loop combined(parallel)
! CHECK:         }{{.*}} seq {{ *}}seqUnroll([4]) seqUnrollDeviceType([#acc.device_type<none>])
