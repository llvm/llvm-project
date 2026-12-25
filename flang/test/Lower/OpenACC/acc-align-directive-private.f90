! The private copies that OpenACC makes of a variable with a !DIR$ ALIGN
! directive do not get the requested alignment yet. Lowering warns about them
! through the ordinary diagnostics, so the warning flags apply.

! RUN: %flang_fc1 -fopenacc -emit-hlfir -o /dev/null %s 2>&1 | FileCheck %s --implicit-check-not="private copy"
! RUN: %flang_fc1 -fopenacc -emit-hlfir -o /dev/null -w %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: %flang_fc1 -fopenacc -emit-hlfir -o /dev/null -Wno-ignored-directive %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: not %flang_fc1 -fopenacc -emit-hlfir -o /dev/null -Werror %s 2>&1 | FileCheck %s --implicit-check-not="private copy"

! QUIET-NOT: warning:

subroutine test_private()
  !dir$ align(64) :: a
  real :: a(10)
  integer :: i
  !$acc parallel loop private(a)
  ! CHECK: acc-align-directive-private.f90:[[@LINE-1]]:31: warning: !DIR$ ALIGN is ignored for the private copy of 'a' [-Wignored-directive]
  do i = 1, 10
    a(i) = 1.0
  end do
end subroutine

! A combined construct lowers the clause more than once and warns once.
subroutine test_firstprivate()
  !dir$ align(64) :: b
  real :: b(10), x(10)
  integer :: i
  !$acc parallel loop firstprivate(b)
  ! CHECK: acc-align-directive-private.f90:[[@LINE-1]]:36: warning: !DIR$ ALIGN is ignored for the private copy of 'b' [-Wignored-directive]
  do i = 1, 10
    x(i) = b(i)
  end do
end subroutine

subroutine test_reduction()
  !dir$ align(64) :: r
  real :: r
  integer :: i
  !$acc parallel loop reduction(+:r)
  ! CHECK: acc-align-directive-private.f90:[[@LINE-1]]:35: warning: !DIR$ ALIGN is ignored for the private copy of 'r' [-Wignored-directive]
  do i = 1, 10
    r = r + 1.0
  end do
end subroutine

subroutine test_do_concurrent()
  !dir$ align(64) :: l, li
  real :: l(10), li(10)
  integer :: i
  !$acc parallel loop
  do concurrent (i = 1:10) local(l) local_init(li)
    ! CHECK: acc-align-directive-private.f90:[[@LINE-1]]:34: warning: !DIR$ ALIGN is ignored for the private copy of 'l' [-Wignored-directive]
    ! CHECK: acc-align-directive-private.f90:[[@LINE-2]]:48: warning: !DIR$ ALIGN is ignored for the private copy of 'li' [-Wignored-directive]
    l(1) = li(1)
  end do
end subroutine

! A data clause that does not privatize makes no private copy.
subroutine test_copy()
  !dir$ align(64) :: c
  real :: c(10)
  integer :: i
  !$acc parallel loop copy(c)
  do i = 1, 10
    c(i) = 1.0
  end do
end subroutine
