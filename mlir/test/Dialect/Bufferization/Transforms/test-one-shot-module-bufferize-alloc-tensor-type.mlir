// RUN: mlir-opt %s -test-one-shot-module-bufferize="alloc-tensor-keeps-encoding" -split-input-file | FileCheck %s

#enc = #test.tensor_encoding<"hello">

// `allocTensorTypeConverterFn` lowers the encoding of an `alloc_tensor` to the
// layout of its buffer.

// CHECK-LABEL: func.func @alloc_tensor_copy_keeps_encoding(
// CHECK-SAME:    %[[arg:[^:]+]]: memref<4xf32, #test.memref_layout<"hello">>
// CHECK-SAME:  ) -> memref<4xf32, #test.memref_layout<"hello">>
// CHECK:       %[[alloc:.*]] = memref.alloc() {{.*}}: memref<4xf32, #test.memref_layout<"hello">>
// CHECK:       memref.copy %[[arg]], %[[alloc]]
// CHECK:       return %[[alloc]]
func.func @alloc_tensor_copy_keeps_encoding(%arg: tensor<4xf32, #enc>)
    -> tensor<4xf32, #enc> {
  %0 = bufferization.alloc_tensor() copy(%arg) : tensor<4xf32, #enc>
  return %0 : tensor<4xf32, #enc>
}

// -----

#enc = #test.tensor_encoding<"hello">

// CHECK-LABEL: func.func @alloc_tensor_keeps_encoding()
// CHECK-SAME:    -> memref<4xf32, #test.memref_layout<"hello">>
// CHECK:       %[[alloc:.*]] = memref.alloc() {{.*}}: memref<4xf32, #test.memref_layout<"hello">>
// CHECK:       return %[[alloc]]
func.func @alloc_tensor_keeps_encoding() -> tensor<4xf32, #enc> {
  %0 = bufferization.alloc_tensor() : tensor<4xf32, #enc>
  return %0 : tensor<4xf32, #enc>
}
