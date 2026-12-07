// RUN: %clang_cc1 -o - -emit-interface-stubs %s | FileCheck %s
// RUN: %clang -emit-interface-stubs -emit-merged-ifs -o - %S/object.ifs | FileCheck %s

// Update this check whenever the emitted IFS format version changes.

// CHECK:      --- !ifs-v1
// CHECK-NEXT: IfsVersion: 3.1{{$}}
