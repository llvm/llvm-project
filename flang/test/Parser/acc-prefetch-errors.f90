! RUN: not %flang_fc1 -fopenacc -fsyntax-only %s 2>&1 | FileCheck %s

subroutine sub(a, n)
  integer :: n, i
  real :: a(n)
  !$acc parallel loop
  do i = 1, n
    ! CHECK: acc-prefetch-errors.f90:[[@LINE+1]]:19: error: expected '('
    !$acc prefetch
    ! CHECK: acc-prefetch-errors.f90:[[@LINE+1]]:20: error: expected '/'
    !$acc prefetch()
    ! CHECK: acc-prefetch-errors.f90:[[@LINE+1]]:28: error: expected ')'
    !$acc prefetch(readonly: a)
    a(i) = 0.0
  end do
end subroutine
