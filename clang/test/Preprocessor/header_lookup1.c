// RUN: %clang_cc1 %s -E | FileCheck %s

// CHECK: stddef.h{{.*}}3

#include <stddef.h>
