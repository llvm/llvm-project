! An invalid DATA statement repeat count must be diagnosed when no other error
! has been reported before it.  This used to crash in SetError(), so each case
! needs its own compilation.
! RUN: not %flang_fc1 -cpp -DCASE=1 %s 2>&1 | FileCheck %s --check-prefix=CASE1
! RUN: not %flang_fc1 -cpp -DCASE=2 %s 2>&1 | FileCheck %s --check-prefix=CASE2
! RUN: not %flang_fc1 -cpp -DCASE=3 %s 2>&1 | FileCheck %s --check-prefix=CASE3
subroutine s
  type t
    integer :: n
  end type
  type(t), parameter :: c = t(2)
  integer :: a(2), x
#if CASE == 1
  !CASE1: :[[@LINE+1]]:12: error: 'x' is not an array
  data a / x(1)*5 /
#elif CASE == 2
  !CASE2: :[[@LINE+1]]:12: error: 'n' is not an array
  data a / c%n(1)*5 /
#elif CASE == 3
  !CASE3: :[[@LINE+1]]:12: error: 't' is not an object that can appear in an expression
  data a / t*5 /
#endif
end subroutine
