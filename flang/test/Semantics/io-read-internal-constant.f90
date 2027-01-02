! RUN: %python %S/test_errors.py %s %flang_fc1
! The internal file of a READ must be a variable (F2023 R1203, R905).
module m
  implicit none
  character(len=2), target, save :: buf = '42'
  type t
    character(len=2), pointer :: ptr
    character(len=2) :: c(2) = '42'
  end type
  type(t), parameter :: k = t(buf)
  character(len=*), parameter :: s = '42'
  character(len=2), parameter :: arr(2) = ['ab', 'cd']
contains
  function ptrfunc() result(r)
    character(len=2), pointer :: r
    r => buf
  end function
  function func() result(r)
    character(len=2) :: r
    r = '42'
  end function
  subroutine valid(c, i)
    character(len=*), intent(in) :: c
    integer, intent(out) :: i
    read(c, *) i
    ! The target of a pointer component is not a subobject of the constant.
    read(k%ptr, *) i
    read(k%ptr(1:1), *) i
    ! A reference to a function with a data pointer result is a variable.
    read(ptrfunc(), *) i
    ! An associate name is a variable, even when its selector is a constant.
    associate (x => arr)
      read(x(1), *) i
    end associate
  end subroutine
  subroutine invalid(i, n)
    integer, intent(out) :: i
    integer, intent(in) :: n
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=2_8)
    read(s, *) i
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=1_8)
    read(arr(1)(1:1), *) i
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=2_8)
    read(arr(n), *) i
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=2_8)
    read(k%c(n), *) i
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=2_8)
    read(func(), *) i
  end subroutine
end module
