!RUN: %python %S/test_errors.py %s %flang_fc1

! Test that POINTER with PARAMETER doesn't crash.

subroutine s1
  !ERROR: 'a' may not have both the POINTER and PARAMETER attributes
  pointer a
  !ERROR: PARAMETER attribute not allowed on 'a'
  parameter(a=3)
end subroutine

subroutine s2
  !ERROR: 'b' may not have both the POINTER and PARAMETER attributes
  integer, pointer :: b
  !ERROR: PARAMETER attribute not allowed on 'b'
  parameter(b=3)
end subroutine

! The PARAMETER statement comes first, so the named constant already has a
! value when the pointer initialization is processed.
subroutine s3
  integer, target, save :: t
  parameter(i=1)
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer :: i => t
end subroutine

subroutine s4
  parameter(i=1)
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer :: i => null()
end subroutine

subroutine s5
  parameter(i=1)
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer :: i
end subroutine

! The explicit SAVE error must still be reported.
subroutine s6
  integer, target, save :: t
  !ERROR: 'i' may not have both the SAVE and PARAMETER attributes
  !ERROR: The entity 'i' with an explicit SAVE attribute must be a variable, procedure pointer, or COMMON block
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer, parameter, save :: i => t
end subroutine
