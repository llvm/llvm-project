! The copies made for the LOCAL and LOCAL_INIT specifiers of DO CONCURRENT do
! not get the alignment that a !DIR$ ALIGN directive requests for the host
! variable yet. Lowering warns about them through the ordinary diagnostics, so
! the warning flags apply.

! RUN: %flang_fc1 -emit-hlfir -o /dev/null %s 2>&1 | FileCheck %s --implicit-check-not="private copy"
! RUN: %flang_fc1 -emit-hlfir -o /dev/null -w %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: %flang_fc1 -emit-hlfir -o /dev/null -Wno-ignored-directive %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: not %flang_fc1 -emit-hlfir -o /dev/null -Werror %s 2>&1 | FileCheck %s --implicit-check-not="private copy"

! QUIET-NOT: warning:

subroutine s(n)
  integer :: n
  !dir$ align(64) :: a, b, c
  real :: a(10), b(10), c(10)
  integer :: i
  do concurrent (i = 1:n) local(a) local_init(b) shared(c)
    ! CHECK: align-directive-do-concurrent.f90:[[@LINE-1]]:33: warning: !DIR$ ALIGN is ignored for the private copy of 'a' [-Wignored-directive]
    ! CHECK: align-directive-do-concurrent.f90:[[@LINE-2]]:47: warning: !DIR$ ALIGN is ignored for the private copy of 'b' [-Wignored-directive]
    a(1) = b(1) + c(1)
  end do
end subroutine
