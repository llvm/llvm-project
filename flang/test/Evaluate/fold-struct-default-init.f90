! RUN: %python %S/test_folding.py %s %flang_fc1
! Folding of structure constructors that omit a component of derived type
! whose type has default initialization (F'2023 7.5.10 p3).
module m
  type inner
    integer :: x = 1
    real :: y = 2.5
  end type
  type base
    integer :: b = 7
  end type
  type, extends(base) :: child
    integer :: c = 8
  end type
  type outer
    type(inner) :: comp
    type(inner) :: comps(2)
    type(child) :: ch
    integer :: n = 5
  end type
  type nested
    type(outer) :: o
  end type
  type(outer), parameter :: p1 = outer()
  type(outer), parameter :: p2 = outer(n=6)
  type(nested), parameter :: p3 = nested()
  logical, parameter :: test_1 = p1%comp%x == 1 .and. p1%comp%y == 2.5
  logical, parameter :: test_2 = all(p1%comps%x == 1) .and. all(p1%comps%y == 2.5)
  logical, parameter :: test_3 = p1%ch%b == 7 .and. p1%ch%c == 8 .and. p1%n == 5
  logical, parameter :: test_4 = p2%comp%x == 1 .and. p2%n == 6
  logical, parameter :: test_5 = p3%o%comp%x == 1 .and. p3%o%ch%base%b == 7
  logical, parameter :: test_6 = size(p1%comps) == 2
end module
