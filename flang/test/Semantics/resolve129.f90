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

! The Cray pointee initialization error must still be reported when the
! named constant has no prior initializer.
subroutine s7
  pointer(p, i)
  !ERROR: Cray pointee 'i' may not be initialized
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer, parameter :: i => null()
end subroutine

! Do not leave a named constant without an initializer when it had no prior
! value; otherwise CheckCompatibleDistinctUltimates aborts.
module m_dup1
  integer, parameter :: i = 1
end module
module n_dup1
  use m_dup1
end module
!ERROR: Module 'm_dup1' appears multiple times in a compilation unit
!ERROR: 'm_dup1' is already declared in this scoping unit
module m_dup1
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer, parameter :: i => null()
end module
subroutine s8
  use m_dup1
  use n_dup1
  !ERROR: Reference to 'i' is ambiguous
  print *, i
end subroutine

module m_dup2
  integer, parameter :: i = 1
end module
module n_dup2
  use m_dup2
end module
!ERROR: 'm_dup2' is already declared in this scoping unit
module m_dup2
  integer, target, save :: t
  !ERROR: 'i' may not have both the POINTER and PARAMETER attributes
  integer, pointer, parameter :: i => t
end module
subroutine s9
  use m_dup2
  use n_dup2
  !ERROR: Reference to 'i' is ambiguous
  print *, i
end subroutine
