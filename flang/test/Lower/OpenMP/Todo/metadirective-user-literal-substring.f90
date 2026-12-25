! RUN: %flang_fc1 -fopenmp -emit-hlfir -fopenmp-version=52 %s -o - | FileCheck %s
! XFAIL: *

! TODO: Substring equality compares literal parents by identity, not by value
! (blocked by #250743). The conditions should compare equal, so the first
! selector is a strict subset of the second.
! CHECK-LABEL: func.func @_QPtest_repeated_literal_condition(
! CHECK:         fir.if
! CHECK-NEXT:      omp.taskwait
! CHECK-NOT:     omp.taskyield
! CHECK:         return
subroutine test_repeated_literal_condition(i)
  integer, intent(in) :: i
  !$omp metadirective &
  !$omp & when(user={condition('ab'(i:i) == 'a')}: taskyield) &
  !$omp & when(user={condition('ab'(i:i) == 'a')}, &
  !$omp &      implementation={vendor(llvm)}: taskwait)
end subroutine
