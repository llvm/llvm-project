// RUN: %clang -fpack-struct -### %s 2>&1 | FileCheck %s
// RUN: %clang -fpack-struct=8 -### %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-EQ
// RUN: %clang -fpack-struct -fno-pack-struct -### %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-NONE
// RUN: %clang -fpack-struct=8 -fpack-struct -### %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-BOTH

// CHECK: "-cc1"
// CHECK-NOT: "-fpack-struct=
// CHECK-SAME: "-fpack-struct"
// CHECK-NOT: "-fpack-struct=

// CHECK-EQ: "-cc1"
// CHECK-EQ-SAME: "-fpack-struct=8"
// CHECK-EQ-NOT: "-fpack-struct"

// CHECK-NONE: "-cc1"
// CHECK-NONE-NOT: "-fpack-struct

// CHECK-BOTH: "-cc1"
// CHECK-BOTH-SAME: "-fpack-struct=8"
// CHECK-BOTH-SAME: "-fpack-struct"
