// RUN: not %clang_cc1 %s -Eonly 2>&1 | FileCheck %s

// CHECK: error

#define COMM1 / ## /
COMM1

