! RUN: split-file %s %t
! RUN: not %flang_fc1 -emit-hlfir -fcoarray %t/init.f90 -o - 2>&1 | FileCheck %s
! RUN: not %flang_fc1 -emit-hlfir -fcoarray %t/no_init.f90 -o - 2>&1 | FileCheck %s

! The cobounds of a SAVE coarray that depend on a dummy argument are determined
! on entry to the procedure and cannot be evaluated when the coarray is
! allocated at program startup.

! CHECK: not yet implemented: coarray: SAVE coarray with cobounds referencing variables or functions

!--- init.f90
subroutine test_init(n)
  integer, intent(in) :: n
  real, save :: x[n:*] = 1.0
  print *, lcobound(x)
end subroutine

!--- no_init.f90
subroutine test_no_init(n)
  integer, intent(in) :: n
  real, save :: x[n:*]
  print *, lcobound(x)
end subroutine
