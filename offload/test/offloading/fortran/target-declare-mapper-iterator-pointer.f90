! Offloading test checking a declare mapper whose iterator modifier maps a
! section of the POINTER component of each iterated element of an array
! component, including an element whose pointer is disassociated: its section
! maps nothing and nothing is attached to its descriptor.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_pointer
  implicit none

  type :: row_t
    integer, pointer :: p(:) => null()
  end type row_t
  type :: mat_t
    type(row_t) :: r(3)
  end type mat_t

  !$omp declare mapper(m: mat_t :: v) map(to: v) &
  !$omp&  map(iterator(i = 1:3), tofrom: v%r(i)%p(2:3))

  type(mat_t) :: x
  integer, target :: d1(4), d3(4)
  logical :: ok

  d1 = 0
  d3 = 0
  x%r(1)%p => d1
  x%r(3)%p => d3

  !$omp target map(mapper(m): x)
    x%r(1)%p(2) = 12
    x%r(1)%p(3) = 13
    x%r(3)%p(2) = 32
    x%r(3)%p(3) = 33
  !$omp end target

  ok = all(d1 == [0, 12, 13, 0]) .and. all(d3 == [0, 32, 33, 0])
  ok = ok .and. .not. associated(x%r(2)%p)

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
    print *, d1, d3
  end if
end program target_declare_mapper_iterator_pointer

! CHECK: Test passed!
