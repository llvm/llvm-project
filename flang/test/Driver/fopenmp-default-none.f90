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

subroutine s
  integer :: x
  !$omp parallel
  x = 1
  !$omp end parallel
end subroutine
