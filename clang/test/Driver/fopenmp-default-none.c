// Test that -fopenmp-default-none is forwarded to the frontend only together
// with -fopenmp, and that -fno-openmp-default-none overrides it.

// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fopenmp=libomp -fopenmp-default-none %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-ON
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fopenmp=libomp -fno-openmp-default-none -fopenmp-default-none %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-ON
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fopenmp=libomp -fopenmp-default-none -fno-openmp-default-none %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-OFF
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fopenmp=libomp %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-OFF
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fopenmp-default-none %s 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK-OFF,CHECK-UNUSED

// CHECK-UNUSED: warning: argument unused during compilation: '-fopenmp-default-none'
// CHECK-ON: "-cc1"{{.*}} "-fopenmp-default-none"
// CHECK-OFF-NOT: "-fopenmp-default-none"
