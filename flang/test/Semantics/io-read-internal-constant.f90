! RUN: %python %S/test_errors.py %s %flang_fc1
! The internal file of a READ must be a variable, so a named constant or a
! subobject of one is rejected, while a dummy argument with INTENT(IN) is valid.
module m
  implicit none
  character(len=*), parameter :: s = '42'
  character(len=2), parameter :: arr(2) = ['ab', 'cd']
contains
  subroutine intent_in(c, i)
    character(len=*), intent(in) :: c
    integer, intent(out) :: i
    read(c, *) i
  end subroutine
  subroutine test
    integer :: i
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=2_8)
    read(s, *) i
    !ERROR: I/O unit must be a character variable or a scalar integer expression, but is an expression of type CHARACTER(KIND=1,LEN=1_8)
    read(arr(1)(1:1), *) i
  end subroutine
end module
