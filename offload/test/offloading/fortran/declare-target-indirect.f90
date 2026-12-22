! Offloading test for DECLARE TARGET INDIRECT. A procedure pointer set on the
! host to an indirect procedure is called inside a target region, both directly
! and through a dummy procedure of a declare target routine, and again after
! the pointer is reassigned to another indirect procedure.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

module indirect_procedures
  implicit none
contains
  integer function add_one(x)
    !$omp declare target enter(add_one) indirect
    integer, intent(in) :: x
    add_one = x + 1
  end function

  integer function add_two(x)
    !$omp declare target enter(add_two) indirect(.true.)
    integer, intent(in) :: x
    add_two = x + 2
  end function

  integer function invoke(f, x)
    !$omp declare target
    procedure(add_one) :: f
    integer, intent(in) :: x
    invoke = f(x)
  end function
end module

program main
  use indirect_procedures
  use omp_lib, only: omp_is_initial_device
  implicit none
  procedure(add_one), pointer :: fp
  integer :: direct, via_dummy
  logical :: initial_device

  fp => add_one
  !$omp target map(from: direct, via_dummy, initial_device)
    initial_device = omp_is_initial_device()
    direct = fp(10)
    via_dummy = invoke(fp, 20)
  !$omp end target
  if (initial_device) stop 1
  print *, "add_one direct, via dummy:", direct, via_dummy

  fp => add_two
  !$omp target map(from: direct, via_dummy, initial_device)
    initial_device = omp_is_initial_device()
    direct = fp(10)
    via_dummy = invoke(fp, 20)
  !$omp end target
  if (initial_device) stop 1
  print *, "add_two direct, via dummy:", direct, via_dummy
end program

! CHECK: add_one direct, via dummy: 11 21
! CHECK: add_two direct, via dummy: 12 22
