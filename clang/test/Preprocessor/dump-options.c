// RUN: %clang %s -E -dD | FileCheck %s
// RUN: %clang %s -E -dM | FileCheck %s

// CHECK: __INTMAX_MAX__

