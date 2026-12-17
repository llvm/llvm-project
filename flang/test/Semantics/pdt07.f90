! RUN: %python %S/test_errors.py %s %flang_fc1
! Errors in a component's default initializer or KIND expression that
! names a parameterized derived type.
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

subroutine s2
  type leaf(k, j)
    integer, kind :: k
    integer(k), kind :: j
  end type
  type holder(k)
    integer, kind :: k
    !ERROR: Type of type parameter 'j' (__builtin_int(__builtin_int(k,kind=4),kind=8)) is not a valid kind of INTEGER
    integer(kind=merge(8, 4, storage_size([leaf(k, 1)::]) > 0)) :: n
  end type
  type(holder(3)) :: h
end
