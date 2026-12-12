! Offloading test checking a declare mapper whose iterator modifiers map
! elements of an ALLOCATABLE array component and of a plain array component of
! the same variable, with no other member mapped. The descriptor and the plain
! array's elements are both parts of the variable, so one parent spans them
! and a kernel finds each at its place in the variable.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_allocatable_plain
  implicit none

  type :: vec_t
    integer :: n
    integer, allocatable :: a(:)
    integer :: f(6)
  end type vec_t

  ! One clause for both locators, and one clause each with its own range.
  !$omp declare mapper(m1: vec_t :: v) &
  !$omp&  map(iterator(i = 1:3), tofrom: v%f(i), v%a(i))
  !$omp declare mapper(m2: vec_t :: v) &
  !$omp&  map(iterator(i = 1:v%n), tofrom: v%f(i)) &
  !$omp&  map(iterator(j = 1:3), tofrom: v%a(j))

  type(vec_t) :: x
  integer :: i
  logical :: ok

  allocate(x%a(6))
  ok = .true.

  call reset()
  !$omp target map(mapper(m1), tofrom: x)
    do i = 1, 3
      x%a(i) = 40 + i
      x%f(i) = 50 + i
    end do
  !$omp end target
  call check(3, 3)

  x%n = 3
  call reset()
  !$omp target map(mapper(m2), tofrom: x)
    do i = 1, 3
      x%a(i) = 40 + i
      x%f(i) = 50 + i
    end do
  !$omp end target
  call check(3, 3)

  ! Empty range for the plain array: the parent spans the descriptor only.
  x%n = 0
  call reset()
  !$omp target map(mapper(m2), tofrom: x)
    do i = 1, 3
      x%a(i) = 40 + i
    end do
  !$omp end target
  call check(3, 0)

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
  end if

contains

  subroutine reset()
    x%a = 0
    x%f = 0
  end subroutine reset

  ! The first na elements of a and nf elements of f come back from the kernel;
  ! the others keep their host value.
  subroutine check(na, nf)
    integer, intent(in) :: na, nf
    integer :: k
    do k = 1, 6
      if (k <= na) then
        if (x%a(k) /= 40 + k) ok = .false.
      else
        if (x%a(k) /= 0) ok = .false.
      end if
      if (k <= nf) then
        if (x%f(k) /= 50 + k) ok = .false.
      else
        if (x%f(k) /= 0) ok = .false.
      end if
    end do
    if (.not. ok) print *, x%a, x%f
  end subroutine check
end program target_declare_mapper_iterator_allocatable_plain

! CHECK: Test passed!
