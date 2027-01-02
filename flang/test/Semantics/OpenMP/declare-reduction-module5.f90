!RUN: %python %S/../test_errors.py %s %flang -fopenmp -fopenmp-version=60

module defs
  type :: t
    integer :: v = 0
  end type
  !$omp declare reduction(join:t:omp_out%v=omp_out%v+omp_in%v) &
  !$omp& initializer(omp_priv=t(0))
end module

module facade
  use defs, only: t
end module

subroutine consumer1(x)
  use defs, only: t
  type(t) :: x
  integer :: i
  !$omp parallel do reduction(join:x)
  do i = 1, 10
    x%v = x%v + i
  end do
end subroutine

subroutine consumer2(x)
  !ERROR: 'join' cannot be specified in a USE statement
  use defs, only: t, join
  type(t) :: x
  integer :: i
  !$omp parallel do reduction(join:x)
  do i = 1, 10
    x%v = x%v + i
  end do
end subroutine

subroutine consumer3(x)
  use facade, only: t
  type(t) :: x
  integer :: i
  !$omp parallel do reduction(join:x)
  do i = 1, 10
    x%v = x%v + i
  end do
end subroutine

subroutine consumer4(x)
  !ERROR: 'join' cannot be specified in a USE statement
  use facade, only: t, join
  type(t) :: x
  integer :: i
  !$omp parallel do reduction(join:x)
  do i = 1, 10
    x%v = x%v + i
  end do
end subroutine

