! RUN: %python %S/test_errors.py %s %flang_fc1
! A component's default initializer must not use an instantiation of a
! parameterized derived type that is still in progress.
program main
  type outer(k)
    integer, kind :: k
    !ERROR: Initialization expression for 'n' (storage_size([outer::])) cannot be computed as a constant value
    integer(k) :: n = storage_size([outer(k)::])
  end type
  type(outer(2)) :: x
end

subroutine s
  type t(k)
    integer, kind :: k = 2
    !ERROR: Cannot construct value for derived type 't' before it is defined
    integer :: n = storage_size(t(n=1))
    integer :: m = 5
  end type
  type(t) :: x
end
