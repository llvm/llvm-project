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
