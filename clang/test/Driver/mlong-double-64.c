// RUN: %clang --target=powerpc-linux-musl -c -### %s -mlong-double-64 2>&1 | FileCheck %s
// RUN: %clang --target=powerpc64-pc-freebsd12 -c -### %s -mlong-double-64 2>&1 | FileCheck %s
// RUN: %clang --target=powerpc64le-linux-musl -c -### %s -mlong-double-64 2>&1 | FileCheck %s
// RUN: %clang --target=i686-linux-gnu -c -### %s -mlong-double-64 2>&1 | FileCheck %s
// RUN: %clang --target=x86_64-linux-musl -c -### %s -mlong-double-64 2>&1 | FileCheck %s
// RUN: %clang --target=sparc-unknown-linux-gnu -c -### %s -mlong-double-64 2>&1 | FileCheck %s

// CHECK: "-mlong-double-64"

// RUN: not %clang --target=aarch64 -c -### %s -mlong-double-64 2>&1 | FileCheck --check-prefix=ERR %s

// ERR: error: unsupported option '-mlong-double-64' for target 'aarch64'

// RUN: not %clang --target=sparcv9-unknown-linux-gnu -c -### %s -mlong-double-64 2>&1 | FileCheck --check-prefix=SPARCV9-ERR %s

// SPARCV9-ERR: error: unsupported option '-mlong-double-64' for target 'sparcv9-unknown-linux-gnu'
