// RUN: %clang_cc1 -E -I%S %s | FileCheck %s

// CHECK: BODY_OF_FILE
// CHECK-NOT: BODY_OF_FILE

// This #import should have no effect, as we're importing the current file.
#import <import_self.c>

BODY_OF_FILE

