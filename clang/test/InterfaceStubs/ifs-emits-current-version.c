// RUN: %clang_cc1 -o %t.ifs -emit-interface-stubs %s
// RUN: FileCheck %s < %t.ifs
// RUN: %clang -emit-interface-stubs -emit-merged-ifs -o - %t.ifs | FileCheck %s
// RUN: %clang -emit-interface-stubs -emit-merged-ifs -o - %S/object.ifs | FileCheck %s --check-prefix=CHECK-V30

// Update CHECK whenever the IFS format version emitted by -cc1 changes.
// Merging an existing 3.0 IFS stub preserves 3.0 under llvm-ifs auto mode.

// CHECK:      --- !ifs-v1
// CHECK-NEXT: IfsVersion: 3.1{{$}}

// CHECK-V30:      --- !ifs-v1
// CHECK-V30-NEXT: IfsVersion: 3.0{{$}}
