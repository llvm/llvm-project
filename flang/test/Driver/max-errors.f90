! Test the -fmax-errors=<N> option.

! RUN: not %flang_fc1 -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix=NOLIMIT
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=0 %s 2>&1 | FileCheck %s --check-prefix=NOLIMIT
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=1 %s 2>&1 | FileCheck %s --check-prefix=MAX1
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=2 %s 2>&1 | FileCheck %s --check-prefix=MAX2
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=100 %s 2>&1 | FileCheck %s --check-prefix=NOLIMIT
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=3 %s 2>&1 | FileCheck %s --check-prefix=NOLIMIT
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=3 -Wfatal-errors %s 2>&1 | FileCheck %s --check-prefix=MAX1
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=1 -fmax-errors=2 %s 2>&1 | FileCheck %s --check-prefix=MAX2

! The driver forwards the option to the frontend.
! RUN: %flang -### -fsyntax-only -fmax-errors=5 %s 2>&1 | FileCheck %s --check-prefix=DRIVER
! DRIVER: "-fc1"
! DRIVER-SAME: "-fmax-errors=5"

! An invalid value is rejected.
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=abc %s 2>&1 | FileCheck %s --check-prefix=INVALID
! RUN: not %flang_fc1 -fsyntax-only -fmax-errors=-1 %s 2>&1 | FileCheck %s --check-prefix=INVALID
! INVALID: error: invalid value '{{.*}}' in '-fmax-errors={{.*}}'

program p
  implicit none
  x1 = 1
  x2 = 2
  x3 = 3
end program

! NOLIMIT: error: No explicit type declared for 'x1'
! NOLIMIT: error: No explicit type declared for 'x2'
! NOLIMIT: error: No explicit type declared for 'x3'
! NOLIMIT-NOT: compilation terminated

! MAX1: error: No explicit type declared for 'x1'
! MAX1-NOT: error: No explicit type declared for 'x2'
! MAX1-NOT: error: No explicit type declared for 'x3'
! MAX1: compilation terminated: error limit of 1 reached.

! MAX2: error: No explicit type declared for 'x1'
! MAX2: error: No explicit type declared for 'x2'
! MAX2-NOT: error: No explicit type declared for 'x3'
! MAX2: compilation terminated: error limit of 2 reached.
