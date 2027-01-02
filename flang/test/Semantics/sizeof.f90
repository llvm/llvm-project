! RUN: %python %S/test_errors.py %s %flang_fc1
  character(len=20) :: a, b
  if (sizeof(a) == sizeof(x=b)) then
    print *, "pass"
  else
    print *, "fail"
  end if
  !ERROR: unknown keyword argument to intrinsic 'sizeof'
  print *, sizeof(a=a)
contains
  subroutine assumed_size(x)
    use iso_c_binding
    integer(c_int), dimension(*) :: x
    !ERROR: The 'x=' argument to the intrinsic procedure 'sizeof' may not be assumed-size
    print *, sizeof(x)
    !ERROR: The 'x=' argument to the intrinsic procedure 'sizeof' may not be assumed-size
    print *, c_sizeof(x)
  end subroutine
end

subroutine host(x, n)
  use iso_c_binding
  implicit none
  integer(c_int) :: x(*)
  integer :: n, i
  integer(c_size_t) :: k(1)
  do concurrent (i=1:1) shared(x, k)
    !ERROR: The 'x=' argument to the intrinsic procedure 'sizeof' may not be assumed-size
    k(i) = sizeof(x)
  end do
contains
  subroutine inner
    !ERROR: The 'x=' argument to the intrinsic procedure 'sizeof' may not be assumed-size
    print *, c_sizeof(x)
    print *, c_sizeof(x(1:n))
  end subroutine
end subroutine
