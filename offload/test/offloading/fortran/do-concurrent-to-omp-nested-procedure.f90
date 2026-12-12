! Tests that a procedure containing a `do concurrent` loop computes the right
! results both when it is called from the host, where the loop is offloaded,
! and when it is called from another loop that is mapped to the device, where
! the loop runs as part of the calling kernel.

! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-generic -fdo-concurrent-to-openmp=device
! RUN: env LIBOMPTARGET_INFO=16 %libomptarget-run-generic 2>&1 | %fcheck-generic
module ops_m
  implicit none
contains
  pure function scale_vec(x) result(y)
    real, intent(in) :: x(:)
    real, allocatable :: y(:)
    integer :: i
    allocate(y(size(x)))
    do concurrent (i = 1:size(x))
      y(i) = 2.0 * x(i)
    end do
  end function

  pure function total(x) result(s)
    real, intent(in) :: x(:)
    real :: s
    integer :: i
    s = 0.0
    do concurrent (i = 1:size(x)) reduce(+:s)
      s = s + x(i)
    end do
  end function

  pure function shifted(x, c) result(y)
    real, intent(in) :: x(:), c
    real :: y(size(x)), t, u
    integer :: i
    u = c
    do concurrent (i = 1:size(x)) local(t) local_init(u)
      t = x(i) + u
      u = u + 1.0
      y(i) = t + u - (c + 1.0)
    end do
  end function

  ! Calls a procedure with a loop from inside and outside of its own loop.
  pure function twice_scaled(x) result(y)
    real, intent(in) :: x(:)
    real :: y(size(x)), tmp(size(x))
    integer :: i
    tmp = scale_vec(x)
    do concurrent (i = 1:size(x))
      y(i) = sum(scale_vec(tmp(i:i)))
    end do
  end function
end module

program main
  use ops_m
  implicit none
  integer, parameter :: n = 6
  real :: a(n, n), s(n), sh(n, n), ts(n, n)
  real, allocatable :: x(:)
  integer :: col, i

  x = [(real(i), i = 1, n)]

  do concurrent (col = 1:n)
    a(:, col) = scale_vec(x * col)
    s(col) = total(x * col)
    sh(:, col) = shifted(x, real(col))
    ts(:, col) = twice_scaled(x * col)
  end do

  do col = 1, n
    if (any(a(:, col) /= 2.0 * x * col)) stop 1
    if (s(col) /= sum(x) * col) stop 2
    if (any(sh(:, col) /= x + col)) stop 3
    if (any(ts(:, col) /= 4.0 * x * col)) stop 4
  end do

  if (any(scale_vec(x) /= 2.0 * x)) stop 5
  if (total(x) /= sum(x)) stop 6

  print *, "PASS"
end program

! The loop of the main program, with the calls in it, is a single kernel.
! CHECK:     info: Launching kernel {{.+}}_QQmain_l67
! CHECK-NOT: info: Launching kernel

! The loops of the procedures are offloaded when called from the host.
! CHECK:     info: Launching kernel {{.+}}_QMops_mPscale_vec_l18
! CHECK-NOT: info: Launching kernel
! CHECK:     info: Launching kernel {{.+}}_QMops_mPtotal_l28
! CHECK-NOT: info: Launching kernel

! CHECK:     PASS
