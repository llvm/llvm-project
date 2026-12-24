!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=52 %s 2>&1 | FileCheck %s
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 -Werror -Wno-experimental-option %s

subroutine f(x)
  integer :: i, x
  !CHECK-DAG: :[[# @LINE + 2]]:23: warning: APPLY clause is not allowed on TILE directive in OpenMP v5.2
  !CHECK-DAG: :[[# @LINE + 1]]:29: warning: 'loop-modifier' modifier is not allowed on APPLY clause in OpenMP v5.2
  !$omp tile sizes(2) apply(grid: nothing)
  do i = 1, 10
    x = x + 1
  end do
end subroutine
