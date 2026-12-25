! RUN: %flang_fc1 -fsyntax-only %s

module m
  implicit none
  integer :: which = 0

  interface g
    module procedure s_int, s_any
  end interface

contains
  subroutine s_int(x)
    integer, intent(in) :: x
    which = 1
  end subroutine

  subroutine s_any(x)
    type(*), intent(in) :: x(*)
    which = 2
  end subroutine
end module

program test
  use m
  implicit none

  call g(1)
  if (which /= 1) error stop 'Expected s_int'

  call g([1.0, 2.0])
  if (which /= 2) error stop 'Expected s_any'
end program
