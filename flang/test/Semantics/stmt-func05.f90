! RUN: %python %S/test_errors.py %s %flang_fc1 -pedantic
! A statement function dummy argument takes its type from the entity of the
! same name in the enclosing scope, which cannot be assumed-type.

! Definition only.
subroutine s1(a)
  type(*) :: a
  integer :: func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
end subroutine

! F2023 15.6.4
subroutine s2(a, n)
  integer :: a
  integer :: n
  character(len=n) :: func
  !PORTABILITY: The length of CHARACTER statement function result 'func' should be a constant expression [-Wstatement-function-extensions]
  func(a) = "hello"
end subroutine

subroutine s3(a)
  integer :: a
  integer :: c
  real :: func
  func(a) = 1
  c = func(a)
end subroutine

subroutine s4(a)
  integer :: a
  character(len=5) :: func
  func(a) = "hello"
end subroutine

subroutine s5(x)
  character(len=10) :: x
  character(len=10) :: func
  func(x) = x
end subroutine

subroutine s6(x, n)
  integer :: n
  character(len=n) :: x
  integer :: func
  !PORTABILITY: The length of CHARACTER statement function dummy argument 'x' should be a constant expression [-Wstatement-function-extensions]
  func(x) = 1
end subroutine

! Definition plus reference: one error, nothing about the reference.
subroutine s7(a, c)
  type(*) :: a
  integer :: c
  integer :: func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
  c = func(a)
end subroutine

! IMPLICIT NONE: still exactly one error.
subroutine s8(a, c)
  implicit none
  type(*) :: a
  integer :: c, func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
  c = func(42)
end subroutine

! The assumed-type name is the second dummy.
subroutine s9(a, c)
  type(*) :: a
  integer :: i, c, func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(i, a) = i
  c = func(1, a)
end subroutine

! Assumed-rank host: exactly one error.
subroutine s10(b)
  type(*) :: b(..)
  integer :: func
  !ERROR: The name 'b' of a statement function dummy argument may not be the same as an accessible name unless that name is a scalar variable
  func(b) = 1
end subroutine

! The TYPE(*) entity belongs to the host of an internal procedure: the
! statement function dummy makes it inaccessible there (F2023 19.5.1.4 p2
! item (11)), so the dummy is implicitly typed and there is no error.
subroutine s11(a)
  type(*) :: a
contains
  subroutine inner
    integer :: func
    func(a) = 1
  end subroutine
end subroutine
