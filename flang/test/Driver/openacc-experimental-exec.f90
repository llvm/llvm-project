! Test the flag that enables experimental support for executing OpenACC
! constructs. It is passed to the frontend, and it is off by default.

! RUN: %flang -### -fopenacc -fexperimental-openacc-exec %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=FLAG
! FLAG: "-fc1"
! FLAG-SAME: "-fopenacc"
! FLAG-SAME: "-fexperimental-openacc-exec"

! RUN: %flang -### -fopenacc %s 2>&1 | FileCheck %s --check-prefix=NO-FLAG
! NO-FLAG: "-fc1"
! NO-FLAG-SAME: "-fopenacc"
! NO-FLAG-NOT: -fexperimental-openacc-exec

! The flag only applies with -fopenacc is on.
! RUN: %flang -### -fexperimental-openacc-exec %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=UNUSED
! UNUSED: warning: argument unused during compilation: '-fexperimental-openacc-exec'
! UNUSED: "-fc1"
! UNUSED-NOT: "-fexperimental-openacc-exec"

! The frontend accepts the flag.
! RUN: %flang_fc1 -fopenacc -fexperimental-openacc-exec -fsyntax-only %s

program t
end program
