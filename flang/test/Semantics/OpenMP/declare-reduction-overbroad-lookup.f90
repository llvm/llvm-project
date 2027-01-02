! RUN: %flang_fc1 -fdebug-dump-symbols -fopenmp -fopenmp-version=52 %s 2>&1 | FileCheck %s

! This was originally a negative test, i.e. one expecting a compilation
! error. Upon further analysis of the spec it appears that finding the
! reduction in the main program was actually the correct behavior.
! The spec specifies that module directives act as if they appeared in
! the user (eg.[5.2:53:12-13]) with exceptions (eg.[5.2:140:9-17]) that
! don't apply here.

!CHECK: MainProgram scope
!CHECK: op.+: UserReductionDetails TYPE(t)

module m_with_reduction
  type :: t
    integer :: val = 0
  end type
  !$omp declare reduction(+:t:omp_out%val=omp_out%val+omp_in%val) &
  !$omp   initializer(omp_priv=t(0))
end module

module m_proxy
  use m_with_reduction, only: t
end module

program test_overbroad_lookup
  use m_proxy
  type(t) :: x
  integer :: i
  x = t(0)
  !$omp parallel do reduction(+:x)
  do i = 1, 10
    x%val = x%val + 1
  end do
  !$omp end parallel do
  print *, x%val
end program
