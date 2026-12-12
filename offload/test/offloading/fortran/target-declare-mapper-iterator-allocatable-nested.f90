! Offloading test checking a declare mapper whose iterator modifier maps
! elements of an ALLOCATABLE component that carry a mapper of their own. The
! inner mapper maps one member of each element: every selected element reaches
! the device with its value and comes back, and the other member is untouched.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_allocatable_nested
  implicit none

  type :: inner_t
    integer :: val
    integer :: pad
  end type inner_t

  type :: vec_t
    integer :: n
    type(inner_t), allocatable :: items(:)
  end type vec_t

  !$omp declare mapper(mi: inner_t :: w) map(tofrom: w%val)
  !$omp declare mapper(mo: vec_t :: v) map(to: v%n) &
  !$omp&  map(mapper(mi), iterator(i = 1:v%n), tofrom: v%items(i))

  type(vec_t) :: x
  integer :: i
  logical :: ok

  allocate(x%items(5))
  do i = 1, 5
    x%items(i)%val = i
    x%items(i)%pad = -i
  end do
  x%n = 3

  !$omp target map(mapper(mo), tofrom: x)
    do i = 1, x%n
      x%items(i)%val = x%items(i)%val + 100
    end do
  !$omp end target

  ok = .true.
  do i = 1, 5
    if (i <= x%n) then
      if (x%items(i)%val /= i + 100) ok = .false.
    else
      if (x%items(i)%val /= i) ok = .false.
    end if
    ! `pad` is not mapped by the inner mapper and must be untouched.
    if (x%items(i)%pad /= -i) ok = .false.
  end do

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
    print *, x%items(:)%val
  end if
end program target_declare_mapper_iterator_allocatable_nested

! CHECK: Test passed!
