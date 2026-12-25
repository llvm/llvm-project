! Offload test that checks that the components of a mapped derived type are
! mapped again each time the derived type is. The last component of the derived
! type has its own default mapper, so nothing of the derived type remains to be
! mapped after it. The mapping of an allocatable component must not be left
! behind in the device data environment when the construct ends, or the next
! construct finds it and does not copy the new values of the component. Every
! component is modified in place, so the test does not depend on where the
! components are allocated.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic
module m
  implicit none
  type inner_t
    real, allocatable :: a(:)
  end type
  type outer_t
    real, allocatable :: p(:)
    type(inner_t) :: ops(2)
  end type
  type(outer_t), save :: s
contains
  subroutine work(r)
    real, intent(out) :: r(:)
    integer :: i
    !$omp target teams distribute parallel do map(to: s) map(from: r)
    do i = 1, size(r)
      r(i) = s%p(i) * s%ops(1)%a(1) * s%ops(2)%a(1)
    end do
  end subroutine
end module

program main
  use m
  implicit none
  integer, parameter :: n = 8
  real :: r(n)
  integer :: it

  allocate(s%p(n))
  allocate(s%ops(1)%a(1))
  allocate(s%ops(2)%a(1))
  do it = 1, 3
    s%p = real(it)
    s%ops(1)%a = real(it + 1)
    s%ops(2)%a = real(it + 2)
    call work(r)
    if (any(r /= real(it * (it + 1) * (it + 2)))) then
      print *, "FAIL: iteration", it
      stop 1
    end if
  end do
  print *, "PASS"
end program

! CHECK: PASS
