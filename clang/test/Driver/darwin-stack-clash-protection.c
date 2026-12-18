// On Darwin, -f[no-]stack-clash-protection is an alias for -f[no-]stack-check.

// RUN: %clang -target arm64-apple-macosx15.0 %s -fstack-clash-protection -### 2>&1 | FileCheck %s --check-prefix=ENABLE
// RUN: %clang -target arm64-apple-ios12.0 %s -fstack-clash-protection -### 2>&1 | FileCheck %s --check-prefix=ENABLE
// RUN: %clang -target arm64-apple-macosx15.0 %s -fno-stack-check -fstack-clash-protection -### 2>&1 | FileCheck %s --check-prefix=ENABLE
// RUN: %clang -target arm64-apple-macosx15.0 %s -fno-stack-clash-protection -fstack-check -### 2>&1 | FileCheck %s --check-prefix=ENABLE
// ENABLE-NOT: argument unused
// ENABLE: "-cc1"
// ENABLE-SAME: "-fstack-check"
// ENABLE-NOT: "-fstack-clash-protection"

// RUN: %clang -target arm64-apple-macosx15.0 %s -fno-stack-clash-protection -### 2>&1 | FileCheck %s --check-prefix=DISABLE
// RUN: %clang -target arm64-apple-macosx15.0 %s -fstack-check -fno-stack-clash-protection -### 2>&1 | FileCheck %s --check-prefix=DISABLE
// RUN: %clang -target arm64-apple-macosx15.0 %s -fstack-clash-protection -fno-stack-check -### 2>&1 | FileCheck %s --check-prefix=DISABLE
// DISABLE-NOT: argument unused
// DISABLE: "-cc1"
// DISABLE-NOT: "-fstack-check"
// DISABLE-NOT: "-fstack-clash-protection"

// Non-Darwin targets are unaffected: -fstack-clash-protection doesn't imply
// -fstack-check.
// RUN: %clang -target aarch64-linux-gnu %s -fstack-clash-protection -### 2>&1 | FileCheck %s --check-prefix=LINUX
// LINUX: "-fstack-clash-protection"
// LINUX-NOT: "-fstack-check"
