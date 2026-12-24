! RUN: %python %S/../test_errors.py %s %flang -fopenacc

! Check the placement and the objects of the OpenACC prefetch directive.

module prefetch_mod
  type atype
    real :: arr(10)
    real :: s
  end type atype
contains
  subroutine in_routine(a, n, i)
    !$acc routine vector
    integer :: n, i
    real :: a(n)
    !$acc prefetch(a(i), a(1:n))
  end subroutine
end module

subroutine valid(a, aa, p, al, as, t, ta, idx, n, i1, i2, j)
  use prefetch_mod
  integer :: n, i1, i2, j, i
  integer :: idx(n)
  real :: a(n), aa(n, n), as(*)
  real, pointer :: p(:)
  real, allocatable :: al(:)
  type(atype) :: t
  type(atype) :: ta(10)

  !$acc parallel loop
  do i = 1, n
    !$acc prefetch(a)
    !$acc prefetch(a(i))
    !$acc prefetch(a(i1:i2), a(i1:), a(:i2))
    !$acc prefetch(aa(i1:i2, j), aa(i, j), aa(:, j))
    !$acc prefetch(a(idx(i)))
    !$acc prefetch(p, al, p(i), al(i1:i2))
    !$acc prefetch(as(i), as(i1:i2))
    !$acc prefetch(t%arr, t%arr(i), ta(1:2)%arr(1), ta(i)%arr(i1:i2))
    a(i) = aa(i, j)
  end do

  !$acc kernels
  !$acc prefetch(a(1:n))
  a(1) = 0.0
  !$acc end kernels

  !$acc serial
  !$acc prefetch(a(1))
  a(1) = 0.0
  !$acc end serial

  !$acc parallel
  !$acc loop
  do i = 1, n
    !$acc loop seq
    do j = 1, n
      !$acc prefetch(aa(i, j))
      aa(i, j) = 0.0
    end do
  end do
  !$acc end parallel
end subroutine

subroutine invalid(a, as, c, t, ta, x, n, i)
  use prefetch_mod
  integer :: n, i
  real :: a(n), as(*), x
  character(len=10) :: c
  type(atype) :: t
  type(atype) :: ta(10)
  real :: cb1
  common /blk/ cb1

  !ERROR: PREFETCH directive must appear within a compute construct or an accelerator routine
  !$acc prefetch(a(1))

  !$acc data copy(a)
  !ERROR: PREFETCH directive must appear within a compute construct or an accelerator routine
  !$acc prefetch(a(1:n))
  !$acc end data

  !$acc parallel loop
  do i = 1, n
    !ERROR: Only whole arrays, array elements, or subarrays are allowed in PREFETCH directive
    !$acc prefetch(x)
    !ERROR: Only whole arrays, array elements, or subarrays are allowed in PREFETCH directive
    !$acc prefetch(a(1:n:2))
    !ERROR: Only whole arrays, array elements, or subarrays are allowed in PREFETCH directive
    !$acc prefetch(t%s)
    !ERROR: Only whole arrays, array elements, or subarrays are allowed in PREFETCH directive
    !$acc prefetch(ta(i)%s)
    !ERROR: Only whole arrays, array elements, or subarrays are allowed in PREFETCH directive
    !$acc prefetch(c(2:5))
    !ERROR: Common block name '/blk/' is not allowed in PREFETCH directive
    !$acc prefetch(/blk/)
    !ERROR: Whole assumed-size array 'as' may not appear here without subscripts
    !$acc prefetch(as)
    !ERROR: Reference to rank-1 object 'a' has 2 subscripts
    !$acc prefetch(a(i, i))
    a(i) = x
  end do
end subroutine

subroutine not_a_routine(a, n)
  integer :: n, i
  real :: a(n)
  !$acc loop
  do i = 1, n
    !ERROR: PREFETCH directive must appear within a compute construct or an accelerator routine
    !$acc prefetch(a(i))
    a(i) = 0.0
  end do
end subroutine
