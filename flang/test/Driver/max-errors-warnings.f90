! Test -fmax-errors=<N> with warnings and -Werror.

! Without -Werror, warnings before the error limit are emitted and do not count
! toward the limit, while warnings after the limit is reached are suppressed.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=1 %s 2>&1 | FileCheck %s --check-prefix=MAX1

! With -Werror, warnings are treated as errors and count toward the limit.
! RUN: not %flang_fc1 -fsyntax-only -Werror -fmax-errors=1 %s 2>&1 | FileCheck %s --check-prefix=WERROR1
! RUN: not %flang_fc1 -fsyntax-only -Werror -fmax-errors=2 %s 2>&1 | FileCheck %s --check-prefix=WERROR2

program p
  implicit none
  integer(4) :: a
  integer(8) :: b
  a = 1 / 0
  x1 = 1
  b = 2_8 / 0_8
  x2 = 2
end program

! MAX1: warning: INTEGER(4) division by zero
! MAX1: error: No explicit type declared for 'x1'
! MAX1-NOT: warning: INTEGER(8) division by zero
! MAX1-NOT: error: No explicit type declared for 'x2'
! MAX1: compilation terminated: error limit of 1 reached.
! MAX1-NOT: {{.}}

! WERROR1: INTEGER(4) division by zero
! WERROR1-NOT: error: No explicit type declared for 'x1'
! WERROR1: compilation terminated: error limit of 1 reached.
! WERROR1-NOT: {{.}}

! WERROR2: INTEGER(4) division by zero
! WERROR2: error: No explicit type declared for 'x1'
! WERROR2-NOT: INTEGER(8) division by zero
! WERROR2-NOT: error: No explicit type declared for 'x2'
! WERROR2: compilation terminated: error limit of 2 reached.
! WERROR2-NOT: {{.}}
