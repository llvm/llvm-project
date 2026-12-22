! RUN: %python %S/../test_errors.py %s %flang -fopenmp -fopenmp-version=60 -fopenmp-default-none

! Test that -fopenmp-default-none applies to TARGET constructs with
! OpenMP 6.0, which allows the DEFAULT clause on them.

subroutine target_region(a, n)
  integer :: n, x
  integer :: a(n)
  !$omp target map(tofrom: a)
  !ERROR: The DEFAULT(NONE) clause requires that 'n' must be listed in a data-sharing attribute clause
  a(1) = n
  !$omp end target

  !$omp target map(tofrom: a) firstprivate(n)
  a(1) = n
  !$omp end target

  !$omp target default(shared)
  x = 1
  !$omp end target
end subroutine
