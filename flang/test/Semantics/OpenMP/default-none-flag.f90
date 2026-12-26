! RUN: %python %S/../test_errors.py %s %flang -fopenmp -fopenmp-default-none
! RUN: %flang_fc1 -fsyntax-only -fopenmp %s 2>&1 \
! RUN:   | FileCheck %s --allow-empty --check-prefix=NO-FLAG

! Without -fopenmp-default-none, none of the errors below are reported.
! NO-FLAG-NOT: error

! Test that -fopenmp-default-none behaves as if DEFAULT(NONE) was specified on
! all directives that allow the DEFAULT clause.

subroutine parallel_region()
  integer :: a(3), b, c
  integer, parameter :: d = 10
  a = 1
  b = 2
  !$omp parallel private(c)
  !ERROR: The DEFAULT(NONE) clause requires that 'a' must be listed in a data-sharing attribute clause
  a(1:2) = 3
  !ERROR: The DEFAULT(NONE) clause requires that 'b' must be listed in a data-sharing attribute clause
  b = 4
  c = 5 + d
  !$omp end parallel
end subroutine

subroutine task_teams_taskloop(n)
  integer :: n, i, x
  !$omp task
  !ERROR: The DEFAULT(NONE) clause requires that 'x' must be listed in a data-sharing attribute clause
  x = 1
  !$omp end task

  !$omp teams
  !ERROR: The DEFAULT(NONE) clause requires that 'x' must be listed in a data-sharing attribute clause
  x = 2
  !$omp end teams

  !$omp taskloop
  do i = 1, 10
    !ERROR: The DEFAULT(NONE) clause requires that 'x' must be listed in a data-sharing attribute clause
    !ERROR: The DEFAULT(NONE) clause requires that 'n' must be listed in a data-sharing attribute clause
    x = n
  end do
  !$omp end taskloop
end subroutine

! Indices of the associated loop and of sequential loops are predetermined
! private and must not cause an error.
subroutine seq_loop()
  integer :: i, j

  !$omp parallel do
  do i = 1, 10
    do j = 1, 20
    end do
  end do
end subroutine

subroutine combined(a, n)
  integer :: n, i
  integer :: a(n)
  !$omp parallel do shared(a)
  do i = 1, 10
    !ERROR: The DEFAULT(NONE) clause requires that 'n' must be listed in a data-sharing attribute clause
    a(i) = n
  end do
end subroutine

! An explicit DEFAULT clause overrides -fopenmp-default-none.
subroutine explicit_default()
  integer :: x
  !$omp parallel default(shared)
  x = 1
  !$omp end parallel

  !$omp parallel default(firstprivate)
  x = 2
  !$omp end parallel
end subroutine

! Variables that have an explicit data-sharing attribute or are threadprivate
! do not cause an error.
subroutine explicit_dsa()
  integer :: x, y, z
  integer, save :: t
  !$omp threadprivate(t)
  !$omp parallel shared(x) private(y) firstprivate(z)
  x = y + z + t
  !$omp end parallel
end subroutine

! Directives that do not allow the DEFAULT clause are not affected.
subroutine no_default_clause(arr, n)
  integer :: n, i, x
  integer :: arr(n)

  !$omp workshare
  arr = n
  !$omp end workshare

  !$omp do
  do i = 1, n
    arr(i) = x
  end do
  !$omp end do

  !$omp single
  x = n
  !$omp end single

  !$omp sections
  !$omp section
  x = n
  !$omp end sections

  !$omp simd
  do i = 1, n
    arr(i) = x
  end do
  !$omp end simd

  !$omp target data map(tofrom: arr)
  arr = n
  !$omp end target data
end subroutine

! Constructs nested in a region with an implicit DEFAULT(NONE) do not
! inherit it, but references inside them are still checked against it.
subroutine nested(n)
  integer :: n, i, x
  !$omp parallel shared(x)
  !$omp do
  do i = 1, 10
    !ERROR: The DEFAULT(NONE) clause requires that 'n' must be listed in a data-sharing attribute clause
    x = n
  end do
  !$omp end do
  !$omp end parallel
end subroutine
