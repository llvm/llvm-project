! RUN: %python %S/test_errors.py %s %flang_fc1

! The component name in a forward-referenced pointer target must be resolved
! even when the pointer is also a named constant. This is a separate test
! because an error during name resolution would hide the internal error
! "no symbol found for 'c'".
subroutine s
  implicit none
  type dt
    integer :: c
  end type
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer, parameter :: i => t%c
  type(dt), target, save :: t
end subroutine
