// RUN: mlir-opt %s -test-one-shot-module-bufferize="test-tensor-to-memref use-memory-space-1-for-test-tensors" -split-input-file | FileCheck %s

// Function boundaries ask defaultMemorySpaceFn about custom tensor types, not
// only about builtin tensors. Test tensors get memory space 1 and builtin
// tensors the default memory space.

// CHECK-LABEL: func.func @test_tensor_arg_and_result(
// CHECK-SAME:    %[[T:[^:]+]]: memref<4xf64, 1>, %[[B:[^:]+]]: memref<4xf64>
// CHECK-SAME:  ) -> memref<4xf64, 1>
// CHECK:         return %[[T]] : memref<4xf64, 1>
func.func @test_tensor_arg_and_result(%t: !test.test_tensor<[4], f64>,
                                      %b: tensor<4xf64>)
    -> !test.test_tensor<[4], f64> {
  return %t : !test.test_tensor<[4], f64>
}

// -----

// CHECK-LABEL: func.func private @test_tensor_declaration(
// CHECK-SAME:    memref<4xf64, 1>) -> memref<4xf64, 1>
func.func private @test_tensor_declaration(!test.test_tensor<[4], f64>)
    -> !test.test_tensor<[4], f64>

// CHECK-LABEL: func.func @call_test_tensor_declaration(
// CHECK-SAME:    %[[T:[^:]+]]: memref<4xf64, 1>) -> memref<4xf64, 1>
// CHECK:         %[[ALLOC:.*]] = memref.alloc() {{.*}} : memref<4xf64, 1>
// CHECK:         memref.copy %[[T]], %[[ALLOC]]
// CHECK:         %[[R:.*]] = call @test_tensor_declaration(%[[ALLOC]])
// CHECK-SAME:      : (memref<4xf64, 1>) -> memref<4xf64, 1>
// CHECK:         return %[[R]] : memref<4xf64, 1>
func.func @call_test_tensor_declaration(%t: !test.test_tensor<[4], f64>)
    -> !test.test_tensor<[4], f64> {
  %0 = call @test_tensor_declaration(%t)
      : (!test.test_tensor<[4], f64>) -> !test.test_tensor<[4], f64>
  return %0 : !test.test_tensor<[4], f64>
}
