! RUN: %python %S/../test_errors.py %s %flang -fopenacc

! Restrictions on the static and unroll arguments of the VECTOR clause and the
! unroll argument of the SEQ clause.

subroutine valid(a, n)
  integer :: i, j, n
  integer, parameter :: two = 2
  real :: a(n)
  !$acc parallel loop vector(static:two)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$acc parallel loop vector(unroll:*)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$acc parallel loop seq(unroll:4)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$acc parallel loop gang vector(unroll:2) collapse(2)
  do i = 1, n
    do j = 1, n
      a(i) = a(i) + j
    end do
  end do
end subroutine

subroutine size_expr(a, n)
  integer :: i, n
  real :: a(n)
  !ERROR: The STATIC argument of the VECTOR clause must be a positive integer constant expression or '*'
  !$acc parallel loop vector(static:n)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !ERROR: The UNROLL argument of the VECTOR clause must be a positive integer constant expression or '*'
  !$acc parallel loop vector(unroll:0)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !ERROR: The UNROLL argument of the SEQ clause must be a positive integer constant expression or '*'
  !$acc parallel loop seq(unroll:-1)
  do i = 1, n
    a(i) = a(i) + 1
  end do
end subroutine

subroutine at_most_one(a, n)
  integer :: i, n
  real :: a(n)
  !ERROR: At most one STATIC or UNROLL argument may appear on the VECTOR clause
  !$acc parallel loop vector(static:2, unroll:2)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !ERROR: At most one STATIC or UNROLL argument may appear on the VECTOR clause
  !$acc parallel loop vector(unroll:2, unroll:4)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$acc kernels
  !ERROR: At most one length argument may appear on the VECTOR clause
  !$acc loop vector(32, length:64)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$acc end kernels
end subroutine

subroutine with_tile(a, n)
  integer :: i, j, n
  real :: a(n, n)
  !ERROR: TILE clause may not appear with a STATIC or UNROLL argument on the PARALLEL LOOP directive
  !$acc parallel loop tile(2, 2) vector(static:2)
  do i = 1, n
    do j = 1, n
      a(i, j) = 0
    end do
  end do
  !$acc parallel
  !ERROR: TILE clause may not appear with a STATIC or UNROLL argument on the LOOP directive
  !$acc loop seq(unroll:2) tile(2, 2)
  do i = 1, n
    do j = 1, n
      a(i, j) = 0
    end do
  end do
  !$acc end parallel
end subroutine

subroutine on_routine()
  !ERROR: The UNROLL argument is not allowed on the VECTOR clause on the ROUTINE directive
  !$acc routine vector(unroll:2)
end subroutine

subroutine on_routine_seq()
  !ERROR: The UNROLL argument is not allowed on the SEQ clause on the ROUTINE directive
  !$acc routine seq(unroll:2)
end subroutine
