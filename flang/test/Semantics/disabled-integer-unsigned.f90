! RUN: %python %S/test_errors.py %s %flang_fc1 -funsigned -fdisable-integer-2 -fdisable-integer-16
! -fdisable-integer-N also disables UNSIGNED(N), but not LOGICAL(N).
!ERROR: INTEGER(KIND=2) is not an enabled type for this target
integer(2) :: i2
!ERROR: UNSIGNED(KIND=2) is not an enabled type for this target
unsigned(2) :: u2
!ERROR: UNSIGNED(KIND=16) is not an enabled type for this target
unsigned(16) :: u16
unsigned(4) :: u4
logical(2) :: l2
end
