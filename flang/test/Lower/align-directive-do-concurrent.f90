! RUN: %flang_fc1 -emit-hlfir -o - %s 2>&1 | FileCheck %s
! The local copies made for DO CONCURRENT locality specifiers do not honor the
! !DIR$ ALIGN directive of the host variable yet; lowering says so instead of
! silently under-aligning them.

subroutine s(n)
  integer :: n
  !dir$ align(64) :: a, b
  real :: a(10), b(10)
  integer :: i
  do concurrent (i = 1:n) local(a) local_init(b)
    a(1) = b(1)
  end do
end subroutine
! CHECK: warning: loc({{.*}}): the privatized copy of 'a' does not honor its !DIR$ ALIGN(64) directive
! CHECK: warning: loc({{.*}}): the privatized copy of 'b' does not honor its !DIR$ ALIGN(64) directive
! CHECK-LABEL: func.func @_QPs
