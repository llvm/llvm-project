! Offloading test checking a declare mapper that maps other members of the
! variable explicitly, plus elements of an array component via an iterator
! modifier, without mapping the variable itself. The explicit members' parent
! component is widened to also cover the iterated elements, so there is a
! single parent; a second one would be rejected by the runtime as an extension
! of the first. A single explicit member gets that parent too.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_members
  implicit none
  integer, parameter :: n = 4

  type :: rec_t
    integer :: tag
    integer :: a(n)
    integer :: b
  end type rec_t

  !$omp declare mapper(m: rec_t :: v) map(tofrom: v%tag, v%b) &
  !$omp&  map(iterator(i = 1:n), tofrom: v%a(i))
  !$omp declare mapper(m1: rec_t :: v) map(tofrom: v%tag) &
  !$omp&  map(iterator(i = 1:n), tofrom: v%a(i))

  type(rec_t) :: x
  integer :: i
  logical :: ok

  x%tag = 1
  x%b = 2
  x%a = 0

  !$omp target map(mapper(m): x)
    x%tag = x%tag * 10
    x%b = x%b * 10
    do i = 1, n
      x%a(i) = x%tag + x%b + i
    end do
  !$omp end target

  ok = (x%tag == 10) .and. (x%b == 20)
  do i = 1, n
    if (x%a(i) /= 30 + i) ok = .false.
  end do

  x%tag = 1
  x%b = 2
  x%a = 0

  !$omp target map(mapper(m1): x)
    x%tag = x%tag * 10
    do i = 1, n
      x%a(i) = x%tag + i
    end do
  !$omp end target

  ok = ok .and. (x%tag == 10) .and. (x%b == 2)
  do i = 1, n
    if (x%a(i) /= 10 + i) ok = .false.
  end do

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
    print *, x%tag, x%b, x%a
  end if
end program target_declare_mapper_iterator_members

! CHECK: Test passed!
