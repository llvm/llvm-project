! RUN: bbc -fopenacc -emit-hlfir %s -o - 2>&1 | FileCheck %s

subroutine sub(a, n)
  integer :: n, i
  real :: a(n)
  !$acc parallel loop
  do i = 1, n
    !$acc prefetch(a(i))
    a(i) = 0.0
  end do
end subroutine

! CHECK: warning: loc({{.*}}acc-prefetch.f90":8:11): not yet implemented: OpenACC prefetch directive, ignored
! CHECK-LABEL: func.func @_QPsub(
! CHECK: acc.parallel
! CHECK-NOT: prefetch
! CHECK: acc.yield
