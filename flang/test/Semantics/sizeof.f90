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
