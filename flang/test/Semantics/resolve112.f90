! RUN: %python %S/test_errors.py %s %flang_fc1

! If there are 2 or more use-associated symbols
! from different modules with the same name,
! the error should be generated only if
! the name is actually used.
module a
  contains
    function foo()
      foo = 42
    end function foo
end module a

module b
  contains
    function foo()
      foo = 42
    end function foo
end module b

subroutine without_error
  use a
  use b
end subroutine without_error

subroutine with_error
  use a
  use b
  integer :: res
  ! ERROR: Reference to 'foo' is ambiguous
  res = foo()
end subroutine with_error

! Regression test for a crash while reporting an ambiguous reference: the
! ultimate symbol of one of the use-associated names is in a module whose
! declaration had an unresolved derived type, so its owner scope has no name.
module m1
  type t
  end type
end

module m2
  !ERROR: Derived type 't' not found
  !ERROR: Must be a constant value
  type(t) :: tt = t()
  end
  use m1
  use m2
  !ERROR: Reference to 't' is ambiguous
  type(t) t
end
