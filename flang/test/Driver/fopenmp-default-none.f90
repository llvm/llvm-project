! Test that -fopenmp-default-none is forwarded to the frontend only together
! with -fopenmp, and that -fno-openmp-default-none overrides it.

! RUN: %flang -### -c -fopenmp -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-ON
! RUN: %flang -### -c -fopenmp -fno-openmp-default-none -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-ON
! RUN: %flang -### -c -fopenmp -fopenmp-default-none -fno-openmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-OFF
! RUN: %flang -### -c -fopenmp %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-OFF
! RUN: %flang -### -c -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefixes=CHECK-OFF,CHECK-UNUSED

! CHECK-UNUSED: warning: argument unused during compilation: '-fopenmp-default-none'
! CHECK-ON: "-fc1"{{.*}} "-fopenmp-default-none"
! CHECK-OFF-NOT: "-fopenmp-default-none"

! Test that the frontend option enables the implicit DEFAULT(NONE) check.

! RUN: not %flang_fc1 -fsyntax-only -fopenmp -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-ERR
! RUN: %flang_fc1 -fsyntax-only -fopenmp %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-NOERR --allow-empty
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-default-none -fno-openmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-NOERR --allow-empty

! CHECK-ERR: error: The DEFAULT(NONE) clause requires that 'x' must be listed in a data-sharing attribute clause
! CHECK-NOERR-NOT: error

subroutine s
  integer :: x
  !$omp parallel
  x = 1
  !$omp end parallel
end subroutine
