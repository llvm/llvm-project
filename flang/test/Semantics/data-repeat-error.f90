! RUN: %python %S/test_errors.py %s %flang_fc1
! An invalid DATA statement repeat count must be diagnosed when no other error
! has been reported before it.  This used to crash in SetError(), so the first
! subroutine must stay the first one with an error.
subroutine s1
  integer :: a(2), x
  !ERROR: 'x' is not an array
  data a / x(1)*5 /
end subroutine
subroutine s2
  type t
    integer :: n
  end type
  type(t), parameter :: c = t(2)
  integer :: a(2)
  !ERROR: 'n' is not an array
  data a / c%n(1)*5 /
end subroutine
subroutine s3
  type t
    integer :: n
  end type
  integer :: a(2)
  !ERROR: 't' is not an object that can appear in an expression
  data a / t*5 /
end subroutine
