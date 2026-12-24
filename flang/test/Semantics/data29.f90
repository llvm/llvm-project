! RUN: %python %S/test_errors.py %s %flang_fc1 -funsigned -Wno-folding-exception
! A DATA statement object, or a bound or step of a DATA implied DO, that
! depends on a constant expression without a computable value must be diagnosed.
! The DATA statement set used to be dropped silently, or the step taken as 1.
!
! Division by zero never has a value, so these tests do not depend on which
! intrinsic functions can be folded. 1/(i-1) is 1/0 only once the implied DO
! variable i has its value; 1/0 itself would be rejected earlier, as not being
! a constant expression.
subroutine s1
  integer :: g(0:1), h, i
  !ERROR: DATA statement designator 'g(__builtin_int(1_4/(0_4),kind=8))' cannot be computed as a constant value
  data (g(1/(i-1)), i = 1, 1), h / 7, 8 /
end subroutine
subroutine s2
  ! An array section may not appear in a DATA implied DO, so use an unsigned
  ! division by zero, which is accepted as a constant expression.
  integer :: f(4)
  !ERROR: DATA statement designator 'f(__builtin_int(__builtin_int(1U_4/0U_4,kind=4),kind=8):2_8:1_8)' cannot be computed as a constant value
  data f(int(1u/0u):2) / 2*1 /
end subroutine
subroutine s3
  integer :: a(0:4), i, j
  !ERROR: DATA statement implied DO loop upper bound (1_4/(0_4)) cannot be computed as a constant value
  data ((a(j), j = 0, 1/(i-1)), i = 1, 1) / 2*5 /
end subroutine
subroutine s4
  integer :: a(0:4), i, j
  !ERROR: DATA statement implied DO loop lower bound (1_4/(0_4)) cannot be computed as a constant value
  data ((a(j), j = 1/(i-1), 1), i = 1, 1) / 2*5 /
end subroutine
subroutine s5
  integer :: a(0:4), i, j
  !ERROR: DATA statement implied DO loop step (1_4/(0_4)) cannot be computed as a constant value
  data ((a(j), j = 0, 4, 1/(i-1)), i = 1, 1) / 5*5 /
end subroutine
subroutine s6
  integer :: a(0:4), i, j
  ! Reported once, not once per iteration
  !ERROR: DATA statement designator 'a(__builtin_int(1_4/(0_4),kind=8))' cannot be computed as a constant value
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
  !ERROR: DATA statement designator 'a(__builtin_int(p(__builtin_int(1_4/(0_4),kind=8)),kind=8))' cannot be computed as a constant value
  data (a(p(1/(i-1))), i = 1, 1) / 1 /
  !ERROR: DATA statement implied DO loop upper bound (p(__builtin_int(1_4/(0_4),kind=8))) cannot be computed as a constant value
  data ((b(j), j = 0, p(1/(i-1))), i = 1, 1) / 1 /
  !ERROR: DATA statement implied DO loop lower bound (p(__builtin_int(1_4/(0_4),kind=8))) cannot be computed as a constant value
  data ((c(j), j = p(1/(i-1)), 0), i = 1, 1) / 1 /
  !ERROR: DATA statement implied DO loop step (p(__builtin_int(1_4/(0_4),kind=8))) cannot be computed as a constant value
  data ((d(j), j = 0, 1, p(1/(i-1))), i = 1, 1) / 2*1 /
  !ERROR: DATA statement designator 's(1_8)(__builtin_int(p(__builtin_int(1_4/(0_4),kind=8)),kind=8):2_8)' cannot be computed as a constant value
  data (s(i)(p(1/(i-1)):2), i = 1, 1) / 'ab' /
  !ERROR: DATA statement designator 't(1_8)(1_8:__builtin_int(p(__builtin_int(1_4/(0_4),kind=8)),kind=8))' cannot be computed as a constant value
  data (t(i)(1:p(1/(i-1))), i = 1, 1) / 'a' /
end subroutine
subroutine s9
  ! The declared bounds of the array have no value
  integer :: a(0:int(1u/0u)), h
  !ERROR: DATA statement designator 'a(0_8)' cannot be computed as a constant value
  data a(0), h / 1, 2 /
end subroutine
