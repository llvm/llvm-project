! RUN: %python %S/test_errors.py %s %flang_fc1 -funsigned -Wno-folding-exception
! RUN: not %flang_fc1 -funsigned -Wno-folding-exception %s 2>&1 | FileCheck %s
! A DATA statement object, or a bound or step of a DATA implied DO, that
! depends on a constant expression without a computable value must be diagnosed.
! The DATA statement set used to be dropped silently, or the step taken as 1.
!
! These tests need an expression that is accepted as a constant expression but
! has no value when the DATA statement is processed:
! - A reference to an intrinsic function that flang cannot fold would do, but
!   only until folding is implemented for that function.
! - Division by zero never has a value, but 1/0 is rejected earlier, as not
!   being a constant expression.
! - 1/(i-1), where the implied DO variable i has only the value 1, is accepted,
!   because the divisor is not known to be zero until i gets its value. It is
!   used wherever an implied DO is possible.
! - int(1u/0u) is used elsewhere. It is accepted because only INTEGER division
!   is checked for a zero divisor.
subroutine s1
  integer :: g(0:1), h, i
  !ERROR: DATA statement designator 'g(1/(i-1))' cannot be computed as a constant value
  data (g(1/(i-1)), i = 1, 1), h / 7, 8 /
  ! The message quotes and locates the source; a note has the evaluated form
  !CHECK: data-unfoldable.f90:[[@LINE-2]]:9: error: DATA statement designator 'g(1/(i-1))' cannot be
  !CHECK: data-unfoldable.f90:[[@LINE-3]]:9: Evaluated as 'g(__builtin_int(1_4/(0_4),kind=8))'
end subroutine
subroutine s2
  ! An array section may not appear in a DATA implied DO
  integer :: f(4)
  !ERROR: DATA statement designator 'f(int(1u/0u):2)' cannot be computed as a constant value
  data f(int(1u/0u):2) / 2*1 /
end subroutine
subroutine s3
  integer :: a(0:4), i, j
  !ERROR: DATA statement implied DO loop upper bound '1/(i-1)' cannot be computed as a constant value
  data ((a(j), j = 0, 1/(i-1)), i = 1, 1) / 2*5 /
end subroutine
subroutine s4
  integer :: a(0:4), i, j
  !ERROR: DATA statement implied DO loop lower bound '1/(i-1)' cannot be computed as a constant value
  data ((a(j), j = 1/(i-1), 1), i = 1, 1) / 2*5 /
end subroutine
subroutine s5
  integer :: a(0:4), i, j
  !ERROR: DATA statement implied DO loop step '1/(i-1)' cannot be computed as a constant value
  data ((a(j), j = 0, 4, 1/(i-1)), i = 1, 1) / 5*5 /
end subroutine
subroutine s6
  integer :: a(0:4), i, j
  ! Reported once, not once per iteration
  !ERROR: DATA statement designator 'a(j+1/(i-1))' cannot be computed as a constant value
  data ((a(j+1/(i-1)), j = 0, 4), i = 1, 1) / 5*5 /
end subroutine
subroutine s7
  ! Only the named constant's own error, nothing more for the DATA uses
  !ERROR: Must be a constant value
  integer, parameter :: k = 1/0
  integer :: a(0:1), b(0:1), i
  data a(k) / 1 /
  data (b(i), i = 0, k) / 2 /
end subroutine
subroutine s8
  ! The named constant is valid here, so the DATA uses must be diagnosed
  integer, parameter :: p(0:1) = [0, 1]
  integer :: a(0:1), b(0:1), c(0:1), d(0:1), i, j
  character(4) :: s(1), t(1)
  !ERROR: DATA statement designator 'a(p(1/(i-1)))' cannot be computed as a constant value
  data (a(p(1/(i-1))), i = 1, 1) / 1 /
  !ERROR: DATA statement implied DO loop upper bound 'p(1/(i-1))' cannot be computed as a constant value
  data ((b(j), j = 0, p(1/(i-1))), i = 1, 1) / 1 /
  !ERROR: DATA statement implied DO loop lower bound 'p(1/(i-1))' cannot be computed as a constant value
  data ((c(j), j = p(1/(i-1)), 0), i = 1, 1) / 1 /
  !ERROR: DATA statement implied DO loop step 'p(1/(i-1))' cannot be computed as a constant value
  data ((d(j), j = 0, 1, p(1/(i-1))), i = 1, 1) / 2*1 /
  !ERROR: DATA statement designator 's(i)(p(1/(i-1)):2)' cannot be computed as a constant value
  data (s(i)(p(1/(i-1)):2), i = 1, 1) / 'ab' /
  !ERROR: DATA statement designator 't(i)(1:p(1/(i-1)))' cannot be computed as a constant value
  data (t(i)(1:p(1/(i-1))), i = 1, 1) / 'a' /
end subroutine
subroutine s9
  ! The declared bounds of the array have no value
  integer :: a(0:int(1u/0u)), h
  !ERROR: DATA statement designator 'a(0)' cannot be computed as a constant value
  data a(0), h / 1, 2 /
end subroutine
