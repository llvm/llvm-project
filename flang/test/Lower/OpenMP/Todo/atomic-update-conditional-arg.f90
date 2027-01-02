! Test the TODO for a conditional argument (F2023 R1526) that is an operand of
! an ATOMIC UPDATE operation. Lowering evaluates the operands before the
! atomic region, and it can't do that for a conditional argument yet.
! RUN: split-file %s %t
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp -o - %t/two-arguments.f90 2>&1 | FileCheck %s
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp -o - %t/three-arguments.f90 2>&1 | FileCheck %s
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp -o - %t/two-conditional-arguments.f90 2>&1 | FileCheck %s

! CHECK: not yet implemented: conditional argument as an operand of an ATOMIC UPDATE operation

!--- two-arguments.f90
subroutine test(flag, a, b, c)
  logical :: flag
  integer :: a, b, c
  !$omp atomic update
  a = max(a, (flag ? b : c))
end subroutine

!--- three-arguments.f90
! Semantic analysis rewrites MIN and MAX of three or more arguments to
! min(a, min(...)), which must not drop the conditional argument.
subroutine test(flag, a, b, c)
  logical :: flag
  integer :: a, b, c
  !$omp atomic update
  a = min(a, (flag ? b : c), 4)
end subroutine

!--- two-conditional-arguments.f90
! The atomic variable is the only argument that is an expression.
subroutine test(flag, a, b, c)
  logical :: flag
  integer :: a, b, c
  !$omp atomic update
  a = min(a, (flag ? b : c), (flag ? c : b))
end subroutine
