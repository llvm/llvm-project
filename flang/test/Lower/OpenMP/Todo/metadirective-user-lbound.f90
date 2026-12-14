! RUN: %flang_fc1 -fopenmp -emit-hlfir -fopenmp-version=52 %s -o - | FileCheck %s
! XFAIL: *

! TODO: Constant array equality ignores lower bounds (#249051). The LBOUND
! expressions are different, so clause order should break the tie and
! TASKWAIT should be tested before the implicit NOTHING.
! CHECK-LABEL: func.func @_QPtest_lbound_conditions(
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskwait
! CHECK:         return
subroutine test_lbound_conditions(d)
  integer, intent(in) :: d
  integer, parameter :: a(0:1) = [1, 2]
  integer, parameter :: b(2:3) = [1, 2]
  !$omp metadirective &
  !$omp & when(user={condition(lbound(a, dim=d) >= 0)}: taskwait) &
  !$omp & when(user={condition(lbound(b, dim=d) >= 0)}, &
  !$omp &      implementation={vendor(llvm)}:)
end subroutine
