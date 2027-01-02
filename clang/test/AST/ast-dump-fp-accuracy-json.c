// RUN: %clang_cc1 -triple x86_64 -ast-dump=json %s | FileCheck %s

// CHECK:      "name": "func"
// CHECK:      "kind": "CompoundStmt"
// CHECK:      "fpoptions": {
// CHECK-NEXT:  "FPAccuracy": 2.5
// CHECK-NEXT: }
// CHECK:      "kind": "CompoundStmt"
// CHECK:      "fpoptions": {
// CHECK-NEXT:  "FPAccuracy": "default"
// CHECK-NEXT: }
// CHECK:      "kind": "CompoundStmt"
// CHECK:      "fpoptions": {
// CHECK-NEXT:  "FPAccuracy": 0
// CHECK-NEXT: }
void func(void) {
#pragma clang fp accuracy(2.5)
  {
#pragma clang fp accuracy(default)
  }
  {
#pragma clang fp accuracy(0)
  }
}
