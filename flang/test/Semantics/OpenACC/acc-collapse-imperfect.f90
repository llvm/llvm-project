! RUN: %python %S/../test_errors.py %s %flang -fopenacc -fsyntax-only

! Check that COLLAPSE without FORCE rejects a statement after an inner loop
! that is still to be collapsed.

subroutine trailing_parallel_loop()
  integer :: i, j
  integer, parameter :: n = 4, m = 3
  real :: a(n, m), e(n)
  !ERROR: Not enough perfectly nested loops for COLLAPSE(2) clause, found 1, expected 1 more; use COLLAPSE(FORCE:n) if the intervening code may execute more than once per outer iteration
  !$acc parallel loop collapse(2)
  do i = 1, n
    do j = 1, m
      a(i, j) = 1.0
    end do
    e(i) = 2.0
  end do
end subroutine

subroutine trailing_kernels_loop()
  integer :: i, j
  integer, parameter :: n = 4, m = 3
  real :: a(n, m), e(n)
  !ERROR: Not enough perfectly nested loops for COLLAPSE(2) clause, found 1, expected 1 more; use COLLAPSE(FORCE:n) if the intervening code may execute more than once per outer iteration
  !$acc kernels loop collapse(2)
  do i = 1, n
    do j = 1, m
      a(i, j) = 1.0
    end do
    e(i) = 2.0
  end do
end subroutine

subroutine trailing_loop()
  integer :: i, j
  integer, parameter :: n = 4, m = 3
  real :: a(n, m), e(n)
  !$acc parallel
  !ERROR: Not enough perfectly nested loops for COLLAPSE(2) clause, found 1, expected 1 more; use COLLAPSE(FORCE:n) if the intervening code may execute more than once per outer iteration
  !$acc loop collapse(2)
  do i = 1, n
    do j = 1, m
      a(i, j) = 1.0
    end do
    e(i) = 2.0
  end do
  !$acc end parallel
end subroutine

subroutine trailing_middle_level()
  integer :: i, j, k
  integer, parameter :: n = 4
  real :: a(n, n, n), e(n, n)
  !ERROR: Not enough perfectly nested loops for COLLAPSE(3) clause, found 2, expected 1 more; use COLLAPSE(FORCE:n) if the intervening code may execute more than once per outer iteration
  !$acc parallel loop collapse(3)
  do i = 1, n
    do j = 1, n
      do k = 1, n
        a(i, j, k) = 1.0
      end do
      e(i, j) = 2.0
    end do
  end do
end subroutine

! A statement after the innermost collapsed loop is part of its body.
subroutine trailing_innermost_body()
  integer :: i, j, k
  integer, parameter :: n = 4
  real :: a(n, n)
  !$acc parallel loop collapse(2)
  do i = 1, n
    do j = 1, n
      do k = 1, n
        a(i, j) = 1.0
      end do
      a(i, j) = a(i, j) + 1.0
    end do
  end do
end subroutine

subroutine trailing_force()
  integer :: i, j
  integer, parameter :: n = 4, m = 3
  real :: a(n, m), e(n)
  !$acc parallel loop collapse(force:2)
  do i = 1, n
    do j = 1, m
      a(i, j) = 1.0
    end do
    e(i) = 2.0
  end do
end subroutine

! The terminating CONTINUE of a labeled DO stays in the loop body.
subroutine labeled_terminator()
  integer :: i, j
  integer, parameter :: n = 4, m = 3
  real :: a(n, m)
  !$acc parallel loop collapse(2)
  do 20 i = 1, n
    do 10 j = 1, m
      a(i, j) = 1.0
10  continue
20 continue
end subroutine
