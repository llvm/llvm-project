! Offloading test checking a declare mapper whose only map clause iterates over
! elements of ALLOCATABLE components, with a runtime range that is empty. The
! list items then act as if they were not specified: nothing of the variable is
! mapped, not even the components' descriptors, so the variable does not become
! device-present and a present modifier on the outer map has nothing to check.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_allocatable_empty
  use iso_c_binding, only: c_loc
  use omp_lib, only: omp_get_default_device, omp_target_is_present
  implicit none

  ! The descriptor of a is the first component, at the address of the variable.
  type :: vec_t
    integer, allocatable :: a(:)
    integer :: n
  end type vec_t

  !$omp declare mapper(m: vec_t :: v) map(iterator(i = 1:v%n), to: v%a(i))

  ! Two components and no other member: the variable's partial parent groups
  ! only the two descriptors.
  type :: pair_t
    integer, allocatable :: a(:)
    integer, allocatable :: b(:)
    integer :: n
  end type pair_t

  !$omp declare mapper(m2: pair_t :: v) &
  !$omp&  map(iterator(i = 1:v%n), to: v%a(i), v%b(i))

  type(vec_t), target :: x
  type(pair_t), target :: y
  integer :: dev
  logical :: ok

  dev = omp_get_default_device()
  allocate(x%a(4))
  x%a = 1

  x%n = 0
  !$omp target enter data map(present, mapper(m), to: x)
  ok = (omp_target_is_present(c_loc(x), dev) == 0)
  !$omp target exit data map(mapper(m), release: x)

  ! Non-empty range: the descriptor is mapped with the elements.
  x%n = 4
  !$omp target enter data map(mapper(m), to: x)
  ok = ok .and. (omp_target_is_present(c_loc(x), dev) /= 0)
  ok = ok .and. (omp_target_is_present(c_loc(x%a(4)), dev) /= 0)
  !$omp target exit data map(mapper(m), release: x)
  ok = ok .and. (omp_target_is_present(c_loc(x), dev) == 0)

  allocate(y%a(4), y%b(4))
  y%a = 1
  y%b = 2
  y%n = 0
  !$omp target enter data map(present, mapper(m2), to: y)
  ok = ok .and. (omp_target_is_present(c_loc(y), dev) == 0)
  !$omp target exit data map(mapper(m2), release: y)

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
  end if
end program target_declare_mapper_iterator_allocatable_empty

! CHECK: Test passed!
