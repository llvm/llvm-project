// RUN: mlir-opt %s --sparsifier -verify-diagnostics

// Tensor element types that are not valid memref element types are rejected
// before starting the sparsification and bufferization pipeline.
// expected-error @below{{cannot bufferize tensor with invalid memref element type}}
func.func @non_memref_element_type(%arg0: tensor<13x21x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>) {
  return
}
