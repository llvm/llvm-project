// RUN: mlir-opt %s -test-scf-unterminated-printer | FileCheck %s

// CHECK: scf.if %{{.*}} {
// CHECK-NEXT: } else {
// CHECK-NEXT: }
// CHECK: scf.if %{{.*}} {
// CHECK-NEXT: %{{.*}} = arith.constant 0 : i32
// CHECK-NEXT: } else {
// CHECK-NEXT: }
// CHECK: scf.loop token(%{{.*}}) {
// CHECK-NEXT: }
func.func @print_partial_scf(%cond: i1) {
  return
}
