! Test the -fmax-errors=<N> option.

! --- Driver: the option is forwarded to the frontend. ---
! RUN: %flang -### -fsyntax-only -fmax-errors=5 %s 2>&1 | FileCheck %s --check-prefix=DRIVER
! DRIVER: "-fc1"
! DRIVER-SAME: "-fmax-errors=5"

! --- Driver: invalid values are rejected. ---
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=abc %s 2>&1 | FileCheck %s --check-prefix=INVALID
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=-1 %s 2>&1 | FileCheck %s --check-prefix=INVALID
! INVALID: error: invalid value '{{.*}}' in '-fmax-errors={{.*}}'

! --- Option behavior. ---
! The program below has 3 errors. The ALL prefix checks that all of them are
! reported and that the "compilation terminated" note is not printed.

! No limit is the default.
! RUN: not %flang_fc1 -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix=ALL
! 0 means no limit.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=0 %s 2>&1 | FileCheck %s --check-prefix=ALL
! The limit is larger than the number of errors, so all errors are reported.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=100 %s 2>&1 | FileCheck %s --check-prefix=ALL
! The limit is exactly the number of errors. No error is hidden, so there is no
! note.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=3 %s 2>&1 | FileCheck %s --check-prefix=ALL

! Stop after the first error.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=1 %s 2>&1 | FileCheck %s --check-prefix=MAX1
! -Wfatal-errors is equivalent to -fmax-errors=1, so it takes precedence over
! a larger limit.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=3 -Wfatal-errors %s 2>&1 | FileCheck %s --check-prefix=MAX1

! Stop after the second error.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=2 %s 2>&1 | FileCheck %s --check-prefix=MAX2
! If the option is repeated, the last one is used.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=1 -fmax-errors=2 %s 2>&1 | FileCheck %s --check-prefix=MAX2

program p
  implicit none
  x1 = 1
  x2 = 2
  x3 = 3
end program

! ALL: error: No explicit type declared for 'x1'
! ALL: error: No explicit type declared for 'x2'
! ALL: error: No explicit type declared for 'x3'
! ALL-NOT: compilation terminated

! MAX1: error: No explicit type declared for 'x1'
! MAX1-NOT: error: No explicit type declared for 'x2'
! MAX1-NOT: error: No explicit type declared for 'x3'
! MAX1: compilation terminated: error limit of 1 reached.

! MAX2: error: No explicit type declared for 'x1'
! MAX2: error: No explicit type declared for 'x2'
! MAX2-NOT: error: No explicit type declared for 'x3'
! MAX2: compilation terminated: error limit of 2 reached.
