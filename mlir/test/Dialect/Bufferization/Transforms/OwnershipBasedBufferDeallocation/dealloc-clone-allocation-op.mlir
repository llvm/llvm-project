// RUN: mlir-opt -ownership-based-buffer-deallocation=allocation-op=test.alloc_buffer \
// RUN:   -split-input-file %s | FileCheck %s

// The pass builds its clones with the `buildClone` of its allocation operation.

// The clone is built into the else block once the `scf.if` exists:
// `test.alloc_buffer` is unable to build a clone in a block that is not part
// of an operation.

// CHECK-LABEL: func @argument_returned(
//  CHECK-SAME:     %[[ARG:.*]]: memref<4xf32>)
//       CHECK:   %[[FALSE:.*]] = arith.constant false
//  CHECK-NEXT:   scf.if %[[FALSE]] -> (memref<4xf32>) {
//  CHECK-NEXT:     scf.yield %[[ARG]]
//  CHECK-NEXT:   } else {
//  CHECK-NEXT:     %[[CLONE:.*]] = test.alloc_buffer : memref<4xf32>
//  CHECK-NEXT:     test.copy(%[[ARG]], %[[CLONE]])
//  CHECK-NEXT:     scf.yield %[[CLONE]]
func.func @argument_returned(%arg0: memref<4xf32>) -> memref<4xf32> {
  return %arg0 : memref<4xf32>
}

// -----

// A value whose ownership is not known is cloned before it is returned.

func.func private @callee() -> memref<4xf32>

// CHECK-LABEL: func @unknown_ownership_returned(
//  CHECK-SAME:     %[[ARG:.*]]: memref<4xf32>)
//       CHECK:   %[[CALL:.*]] = call @callee()
//  CHECK-NEXT:   %[[UNKNOWN:.*]] = builtin.unrealized_conversion_cast %[[CALL]], %[[ARG]]
//  CHECK-NEXT:   %[[CLONE:.*]] = test.alloc_buffer : memref<4xf32>
//  CHECK-NEXT:   test.copy(%[[UNKNOWN]], %[[CLONE]])
//   CHECK-NOT:   scf.if
//       CHECK:   return %[[CLONE]]
func.func @unknown_ownership_returned(%arg0: memref<4xf32>) -> memref<4xf32> {
  %0 = call @callee() : () -> memref<4xf32>
  %1 = builtin.unrealized_conversion_cast %0, %arg0
    : memref<4xf32>, memref<4xf32> to memref<4xf32>
  return %1 : memref<4xf32>
}
