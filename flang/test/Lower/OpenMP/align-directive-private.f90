! The private copies that OpenMP makes of a variable with a !DIR$ ALIGN
! directive do not get the requested alignment yet. Lowering warns about them
! through the ordinary diagnostics, so the warning flags apply.

! RUN: %flang_fc1 -fopenmp -emit-hlfir -o /dev/null %s 2>&1 | FileCheck %s --implicit-check-not="private copy"
! RUN: %flang_fc1 -fopenmp -emit-hlfir -o /dev/null -w %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: %flang_fc1 -fopenmp -emit-hlfir -o /dev/null -Wno-ignored-directive %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: not %flang_fc1 -fopenmp -emit-hlfir -o /dev/null -Werror %s 2>&1 | FileCheck %s --implicit-check-not="private copy"

! QUIET-NOT: warning:

subroutine test_private()
  !dir$ align(64) :: a
  real :: a(10)
  !$omp parallel private(a)
  ! CHECK: align-directive-private.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for the private copy of 'a' [-Wignored-directive]
  a = 1.0
  !$omp end parallel
end subroutine

subroutine test_firstprivate()
  !dir$ align(64) :: b
  real :: b(10)
  !$omp parallel firstprivate(b)
  ! CHECK: align-directive-private.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for the private copy of 'b' [-Wignored-directive]
  b = 1.0
  !$omp end parallel
end subroutine

! One warning for each construct that makes a copy, at that construct.
subroutine test_two_constructs()
  !dir$ align(64) :: c
  real :: c(10)
  integer :: i
  !$omp parallel do lastprivate(c)
  ! CHECK: align-directive-private.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for the private copy of 'c' [-Wignored-directive]
  do i = 1, 10
    c(i) = 1.0
  end do
  !$omp end parallel do
  !$omp task private(c)
  ! CHECK: align-directive-private.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for the private copy of 'c' [-Wignored-directive]
  c = 2.0
  !$omp end task
end subroutine

subroutine test_reduction()
  !dir$ align(64) :: r
  real :: r(10)
  integer :: i
  !$omp parallel do reduction(+:r)
  ! CHECK: align-directive-private.f90:[[@LINE-1]]:21: warning: !DIR$ ALIGN is ignored for the private copy of 'r' [-Wignored-directive]
  do i = 1, 10
    r(i) = r(i) + 1.0
  end do
  !$omp end parallel do
end subroutine

! A shared variable has no private copy.
subroutine test_shared()
  !dir$ align(64) :: s
  real :: s(10)
  !$omp parallel shared(s)
  s = 1.0
  !$omp end parallel
end subroutine
