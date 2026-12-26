! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 -o - %s 2>&1 | FileCheck %s

! CHECK: not yet implemented: Unhandled clause APPLY in REVERSE construct
subroutine reverse_apply(a)
  integer :: a(10), i
  !$omp reverse apply(reversed: unroll)
  do i = 1, 10
    a(i) = i
  end do
end subroutine
