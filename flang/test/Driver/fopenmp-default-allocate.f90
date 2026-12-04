! Check that the driver forwards -fopenmp-default-allocate= to fc1 only when
! OpenMP is enabled.

! RUN: %flang -### -fopenmp -fopenmp-default-allocate=target %s 2>&1 | FileCheck %s --check-prefix=TARGET
! RUN: %flang -### -fopenmp -fopenmp-default-allocate=host %s 2>&1 | FileCheck %s --check-prefix=HOST
! RUN: %flang -### -fopenmp-default-allocate=target %s 2>&1 | FileCheck %s --check-prefix=NO-OPENMP

! TARGET: warning: -fopenmp-default-allocate= is an experimental feature
! TARGET: "-fc1"
! TARGET-SAME: "-fopenmp-default-allocate=target"
! TARGET-NOT: "-use-alloc-runtime"

! HOST: warning: -fopenmp-default-allocate= is an experimental feature
! HOST: "-fc1"
! HOST-SAME: "-fopenmp-default-allocate=host"

! NO-OPENMP-NOT: experimental feature
! NO-OPENMP: warning: argument unused during compilation: '-fopenmp-default-allocate=target'
! NO-OPENMP-NOT: "-fopenmp-default-allocate=target"

! Check that invalid values are rejected at both the driver and frontend level.
! The error message is identical, so a single check prefix is used for both.
! RUN: not %flang -fopenmp -fopenmp-default-allocate=invalid %s 2>&1 | FileCheck %s --check-prefix=INVALID
! RUN: not %flang_fc1 -fopenmp -fopenmp-default-allocate=invalid %s 2>&1 | FileCheck %s --check-prefix=INVALID
! INVALID: error: invalid value 'invalid' in 'fopenmp-default-allocate=', expected one of: target host
