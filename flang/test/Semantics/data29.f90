! RUN: %python %S/test_errors.py %s %flang_fc1
! A DATA statement subscript, or a bound or step of a DATA implied DO, that is
! a constant expression flang cannot evaluate must be diagnosed. The DATA
! statement set used to be dropped silently. COSD is used because flang
! cannot fold it yet; use another such function once it can.
subroutine s1
  integer :: g(0:0), h
  !ERROR: DATA statement designator 'g(__builtin_int(nint(cosd(9.e1_4)),kind=8))' cannot be computed as a constant value
  data g(nint(cosd(90.0))), h / 7, 8 /
end subroutine
subroutine s2
  integer :: f(4)
  !ERROR: DATA statement designator 'f(__builtin_int(nint(cosd(9.e1_4))+1_4,kind=8):2_8:1_8)' cannot be computed as a constant value
  data f(nint(cosd(90.0))+1:2) / 2*1 /
end subroutine
subroutine s3
  integer :: a(0:4), i
  !ERROR: DATA statement implied DO loop upper bound (nint(cosd(0._4))) cannot be computed as a constant value
  data (a(i), i = 0, nint(cosd(0.0))) / 2*5 /
end subroutine
subroutine s4
  integer :: a(0:4), i
  !ERROR: DATA statement implied DO loop lower bound (nint(cosd(9.e1_4))) cannot be computed as a constant value
  data (a(i), i = nint(cosd(90.0)), 1) / 2*5 /
end subroutine
subroutine s5
  integer :: a(0:4), i
  !ERROR: DATA statement implied DO loop step (2_4*nint(cosd(0._4))) cannot be computed as a constant value
  data (a(i), i = 0, 4, nint(cosd(0.0))*2) / 3*5 /
end subroutine
subroutine s6
  integer :: a(0:4), i
  ! Reported once, not once per iteration
  !ERROR: DATA statement designator 'a(__builtin_int(nint(cosd(9.e1_4)),kind=8))' cannot be computed as a constant value
  data (a(i+nint(cosd(90.0))), i = 0, 4) / 5*5 /
end subroutine
subroutine s7
  ! Only the named constant's own error, nothing more for the DATA uses
  !ERROR: Value of named constant 'k' (nint(cosd(9.e1_4))) cannot be computed as a constant value
  integer, parameter :: k = nint(cosd(90.0))
  integer :: a(0:1), b(0:1), i
  data a(k) / 1 /
  data (b(i), i = 0, k) / 2 /
end subroutine
subroutine s8
  ! The named constant is valid here, so the DATA uses must be diagnosed
  integer, parameter :: p(0:1) = [0, 1]
  integer :: a(0:1), b(0:1), c(0:1), d(0:1), i
  character(4) :: s, t
  !ERROR: DATA statement designator 'a(__builtin_int(p(__builtin_int(nint(cosd(9.e1_4)),kind=8)),kind=8))' cannot be computed as a constant value
  data a(p(nint(cosd(90.0)))) / 1 /
  !ERROR: DATA statement implied DO loop upper bound (p(__builtin_int(nint(cosd(9.e1_4)),kind=8))) cannot be computed as a constant value
  data (b(i), i = 0, p(nint(cosd(90.0)))) / 1 /
  !ERROR: DATA statement implied DO loop lower bound (p(__builtin_int(nint(cosd(9.e1_4)),kind=8))) cannot be computed as a constant value
  data (c(i), i = p(nint(cosd(90.0))), 0) / 1 /
  !ERROR: DATA statement implied DO loop step (p(__builtin_int(nint(cosd(0._4)),kind=8))) cannot be computed as a constant value
  data (d(i), i = 0, 1, p(nint(cosd(0.0)))) / 2*1 /
  !ERROR: DATA statement designator 's(__builtin_int(p(__builtin_int(nint(cosd(9.e1_4)),kind=8))+1_4,kind=8):2_8)' cannot be computed as a constant value
  data s(p(nint(cosd(90.0)))+1:2) / 'ab' /
  !ERROR: DATA statement designator 't(1_8:__builtin_int(p(__builtin_int(nint(cosd(0._4)),kind=8)),kind=8))' cannot be computed as a constant value
  data t(1:p(nint(cosd(0.0)))) / 'a' /
end subroutine
subroutine s9
  ! The bounds of the array cannot be folded
  integer :: a(0:1+nint(cosd(90.0))), h
  !ERROR: DATA statement designator 'a(0_8)' cannot be computed as a constant value
  data a(0), h / 1, 2 /
end subroutine
