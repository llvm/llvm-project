! RUN: %python %S/test_errors.py %s %flang_fc1
! Scalar initialization of arrays whose extents overflow when multiplied

integer(8), parameter :: n = huge(0_8)

! Zero-sized arrays are valid, wherever the zero extent appears
integer, parameter :: ok1(n, n, 0) = 1
integer, parameter :: ok2(0, n, n) = 1
integer, parameter :: ok3(n, 0, n) = 1
integer :: ok4(n, n, 0) = 1

!ERROR: Array 'bad1' has too many elements
integer, parameter :: bad1(n, n, 1) = 1
!ERROR: Array 'bad2' has too many elements
integer :: bad2(n, n) = 1
! Reproducer from https://github.com/llvm/llvm-project/issues/101188
!ERROR: Array 'x' has too many elements
real :: x(55555,55555,55555,55555,55555) = 0.0

!ERROR: The size of derived type 't' exceeds the maximum supported size of 9223372036854775807 bytes
type t
  !ERROR: Array 'bad3' has too many elements
  integer :: bad3(n, n) = 1
end type

!ERROR: The size of derived type 't2' exceeds the maximum supported size of 9223372036854775807 bytes
type t2
  !ERROR: Array 'c' has too many elements
  real :: c(55555,55555,55555,55555)
end type
type(t2) :: y = t2(0.0)
end
