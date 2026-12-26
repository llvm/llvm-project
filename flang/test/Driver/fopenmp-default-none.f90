! Test that -fopenmp-default-none is forwarded to the frontend only together
! with -fopenmp, and that -fno-openmp-default-none overrides it.

! RUN: %flang -### -fopenmp %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-OFF
! RUN: %flang -### -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefixes=CHECK-OFF,CHECK-UNUSED
! RUN: %flang -### -fopenmp -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-ON
! RUN: %flang -### -fopenmp -fno-openmp-default-none -fopenmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-ON
! RUN: %flang -### -fopenmp -fopenmp-default-none -fno-openmp-default-none %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=CHECK-OFF

! CHECK-UNUSED: warning: argument unused during compilation: '-fopenmp-default-none'
! CHECK-ON: "-fc1"{{.*}} "-fopenmp-default-none"
! CHECK-OFF-NOT: "-fopenmp-default-none"
