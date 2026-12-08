! Offload test that checks that a reallocated allocatable component of a mapped
! derived type is mapped again. The last component of the derived type has its
! own default mapper, so nothing of the derived type remains to be mapped after
! it. The mapping of an allocatable component must not be left behind in the
! device data environment, or it is found again once the component is
! reallocated at the same host address and the new values are not copied.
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
      r(i) = s%p(i) * s%ops(1)%a(1)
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
  allocate(s%ops(1)%a(1), source=1.0)
  allocate(s%ops(2)%a(1), source=1.0)
  do it = 1, 3
    deallocate(s%p)
    allocate(s%p(n), source=real(it))
    call work(r)
    if (any(r /= real(it))) then
      print *, "FAIL: iteration", it
      stop 1
    end if
  end do
  print *, "PASS"
end program

! CHECK: PASS
