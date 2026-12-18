! RUN: %python %S/test_errors.py %s %flang_fc1
! A statement function dummy argument takes its type from the entity of the
! same name in the enclosing scope, which cannot be assumed-type.

! Definition only.
subroutine s1(a)
  type(*) :: a
  integer :: func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
end subroutine

subroutine s2(a)
  integer :: a
  integer :: c
  real :: func
  func(a) = 1
  c = func(a)
end subroutine

! Definition plus reference: one error, nothing about the reference.
subroutine s3(a, c)
  type(*) :: a
  integer :: c
  integer :: func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
  c = func(a)
end subroutine

! IMPLICIT NONE: still exactly one error.
subroutine s4(a, c)
  implicit none
  type(*) :: a
  integer :: c, func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
  c = func(42)
end subroutine

! The assumed-type name is the second dummy.
subroutine s5(a, c)
  type(*) :: a
  integer :: i, c, func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(i, a) = i
  c = func(1, a)
end subroutine

! Assumed-rank host: exactly one error.
subroutine s6(b)
  type(*) :: b(..)
  integer :: func
  !ERROR: The name 'b' of a statement function dummy argument may not be the same as an accessible name unless that name is a scalar variable
  func(b) = 1
end subroutine

! The TYPE(*) entity belongs to the host of an internal procedure: the
! statement function dummy makes it inaccessible there (F2023 19.5.1.4 p2
! item (11)), so the dummy is implicitly typed and there is no error.
subroutine s7(a)
  type(*) :: a
contains
  subroutine inner
    integer :: func
    func(a) = 1
  end subroutine
end subroutine
