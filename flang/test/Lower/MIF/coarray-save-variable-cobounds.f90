! RUN: split-file %s %t
! RUN: not %flang_fc1 -emit-hlfir -fcoarray %t/init.f90 -o - 2>&1 | FileCheck %s
! RUN: not %flang_fc1 -emit-hlfir -fcoarray %t/no_init.f90 -o - 2>&1 | FileCheck %s
! RUN: not %flang_fc1 -emit-hlfir -fcoarray %t/pure_func.f90 -o - 2>&1 | FileCheck %s
! RUN: %flang_fc1 -emit-hlfir -fcoarray %t/constant.f90 -o - 2>&1 | FileCheck %s --check-prefix=CONST

! The cobounds of a SAVE coarray that depend on a dummy argument are determined
! on entry to the procedure and cannot be evaluated when the coarray is
! allocated at program startup.

! CHECK: not yet implemented: coarray: SAVE coarray with cobounds referencing variables or functions

! Cobounds that are constant expressions are folded and do not hit the TODO.

! CONST-LABEL: func.func @__mif_save_coarrays_allocate()
! CONST:         arith.constant 15 : i64
! CONST:         mif.alloc_coarray {{.*}} uniq_name("_QFtest_constantEx1")
! CONST:         arith.constant 100 : i64
! CONST:         mif.alloc_coarray {{.*}} uniq_name("_QFtest_constantEx2")
! CONST:         arith.constant 32 : i64
! CONST:         mif.alloc_coarray {{.*}} uniq_name("_QFtest_constantEx3")
! CONST:         arith.constant 24 : i64
! CONST:         mif.alloc_coarray {{.*}} uniq_name("_QFtest_constantEx4")
! CONST:         arith.constant -2147483647 : i64
! CONST:         mif.alloc_coarray {{.*}} uniq_name("_QFtest_constantEx5")
! CONST:         arith.constant 16777216 : i64
! CONST:         mif.alloc_coarray {{.*}} uniq_name("_QFtest_constantEx6")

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

!--- pure_func.f90
module m_pure_cobound
  integer :: m = 3
contains
  pure integer function lcb()
    lcb = m
  end function
end module

subroutine test_pure_func()
  use m_pure_cobound
  real, save :: x[lcb():*]
  print *, lcobound(x)
end subroutine

!--- constant.f90
subroutine test_constant()
  real, save :: x1[MIN(20, INT(SQRT(REAL(247)))):*]
  real, save :: x2[MERGE(100,200,.true.):*]
  real, save :: x3[BIT_SIZE(1):*]
  real, save :: x4[DIGITS(1.0):*]
  real, save :: x5[-HUGE(1):*]
  real, save :: x6[ISHFT(1,24):*]
end subroutine
