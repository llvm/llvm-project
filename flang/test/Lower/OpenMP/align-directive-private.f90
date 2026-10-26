! RUN: %flang_fc1 -fopenmp -emit-hlfir -o - %s 2>&1 | FileCheck %s
! The private copy of a variable with a !DIR$ ALIGN directive does not honor
! the directive yet; lowering says so instead of silently under-aligning.

subroutine s()
  !dir$ align(64) :: a
  real :: a(10)
  !$omp parallel private(a)
  a = 1.0
  !$omp end parallel
end subroutine
! CHECK: warning: loc({{.*}}): the privatized copy of 'a' does not honor its !DIR$ ALIGN(64) directive
! CHECK-LABEL: func.func @_QPs
