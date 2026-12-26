// RUN: %clang_cc1 -include %S/file_to_include.h -E %s -fno-caret-diagnostics 2>&1 >/dev/null | FileCheck %s

// CHECK: file successfully included
// CHECK-NOT: file successfully included

// PR3464

