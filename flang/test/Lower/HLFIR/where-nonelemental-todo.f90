! Test the TODO for a non-elemental function reference inside WHERE that is
! only evaluated if a branch of a conditional expression (F2023 R1002) is
! chosen. Such a reference must be evaluated at most once, without mask
! control (F2023 10.2.3.2 p9), which lowering can't schedule yet.
! See https://github.com/llvm/llvm-project/issues/250682.
! RUN: split-file %s %t
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/scalar.f90 2>&1 | FileCheck %s
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/array.f90 2>&1 | FileCheck %s

! CHECK: not yet implemented: conditionally evaluated non-elemental function reference inside WHERE

!--- scalar.f90
! The branches of a scalar conditional expression of numeric type are lowered
! inside a fir.if.
subroutine test(flag, r, y)
  logical :: flag
  real :: r(10), y
  where (r > 0.) r = r + (flag ? sum(r) : y)
end subroutine

!--- array.f90
! The branches of an array conditional expression are lowered inside an
! hlfir.conditional.
subroutine test(flag, r, a, b)
  interface
    function array_func(x)
      real, intent(in) :: x(10)
      real :: array_func(10)
    end function
  end interface
  logical :: flag
  real :: r(10), a(10), b(10)
  where (r > 0.) r = (flag ? array_func(a) : b)
end subroutine
