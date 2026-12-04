// RUN: mlir-opt %s -one-shot-bufferize="bufferize-function-boundaries=1" \
// RUN:   -mlir-print-value-users | FileCheck %s

// Every use of the function argument is bufferized through its own to_buffer
// op, and all of them are folded onto the argument's buffer once the function
// signature is bufferized. The folds must run in IR order so that the use-list
// order of the buffer is the same in every run: each fold adds its use to the
// front of the list, so the users are listed last to first.

// CHECK-LABEL: func.func @to_buffer_fold_order(
//  CHECK-SAME:     %[[buffer:.*]]: memref<8xf32
//       CHECK:   // %[[buffer]] is used by %[[load5:[0-9]+]], %[[load4:[0-9]+]], %[[load3:[0-9]+]], %[[load2:[0-9]+]], %[[load1:[0-9]+]], %[[load0:[0-9]+]]{{$}}
//   CHECK-DAG:   %[[c0:.*]] = arith.constant 0 : index
//   CHECK-DAG:   %[[c1:.*]] = arith.constant 1 : index
//   CHECK-DAG:   %[[c2:.*]] = arith.constant 2 : index
//   CHECK-DAG:   %[[c3:.*]] = arith.constant 3 : index
//   CHECK-DAG:   %[[c4:.*]] = arith.constant 4 : index
//   CHECK-DAG:   %[[c5:.*]] = arith.constant 5 : index
//       CHECK:   %[[load0]] = memref.load %[[buffer]][%[[c0]]]
//       CHECK:   %[[load1]] = memref.load %[[buffer]][%[[c1]]]
//       CHECK:   %[[load2]] = memref.load %[[buffer]][%[[c2]]]
//       CHECK:   %[[load3]] = memref.load %[[buffer]][%[[c3]]]
//       CHECK:   %[[load4]] = memref.load %[[buffer]][%[[c4]]]
//       CHECK:   %[[load5]] = memref.load %[[buffer]][%[[c5]]]
func.func @to_buffer_fold_order(%t: tensor<8xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %e0 = tensor.extract %t[%c0] : tensor<8xf32>
  %e1 = tensor.extract %t[%c1] : tensor<8xf32>
  %e2 = tensor.extract %t[%c2] : tensor<8xf32>
  %e3 = tensor.extract %t[%c3] : tensor<8xf32>
  %e4 = tensor.extract %t[%c4] : tensor<8xf32>
  %e5 = tensor.extract %t[%c5] : tensor<8xf32>
  %s0 = arith.addf %e0, %e1 : f32
  %s1 = arith.addf %s0, %e2 : f32
  %s2 = arith.addf %s1, %e3 : f32
  %s3 = arith.addf %s2, %e4 : f32
  %s4 = arith.addf %s3, %e5 : f32
  return %s4 : f32
}
