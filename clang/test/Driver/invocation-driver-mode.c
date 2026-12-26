// Copying clang to a new location and running it will not work unless it is
// statically linked. Dynamically linked builds typically use relative rpaths,
// which this will break.
// UNSUPPORTED: system-windows, llvm-driver
// REQUIRES: static-libs, symlinks

// RUN: rm -rf %t && mkdir -p %t
// RUN: cp %clang %t/c++
// RUN: ln -s c++ %t/cc
// RUN: ln -s c++ %t/clang
// RUN: ln -s c++ %t/my-wrapper

// Recognized GCC-mode invocation names should stay in C/GCC mode even when
// canonicalization resolves the executable to a C++-mode binary name.
// RUN: %t/cc --no-default-config --target=x86_64-unknown-linux-gnu -### -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-C
// RUN: %t/clang --no-default-config --target=x86_64-unknown-linux-gnu -### -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-C

// Explicit --driver-mode still overrides the invocation name (last one wins).
// RUN: %t/cc --no-default-config --target=x86_64-unknown-linux-gnu --driver-mode=g++ -### -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-CXX
// RUN: %t/cc --no-default-config --target=x86_64-unknown-linux-gnu --driver-mode=g++ --driver-mode=gcc -### -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-C

// Unrecognized invocation names still fall back to the resolved executable name.
// RUN: %t/my-wrapper --no-default-config --target=x86_64-unknown-linux-gnu -### -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-CXX

// Clean up copied binary to avoid disk bloat in test output directories.
// RUN: rm -rf %t

// CHECK-C-NOT: treating 'c' input as 'c++'
// CHECK-C: "-cc1"{{.*}} "-x" "c"

// CHECK-CXX: "-cc1"{{.*}} "-x" "c++"
