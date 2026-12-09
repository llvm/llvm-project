// RUN: mlir-opt %s -one-shot-bufferize="use-encoding-for-memory-space bufferize-function-boundaries" -split-input-file -verify-diagnostics

// With use-encoding-for-memory-space, defaultMemorySpaceFn returns
// std::nullopt for unranked tensors.

// expected-error @+1 {{could not infer memory space for argument #0}}
func.func @unranked_tensor_arg(%t: tensor<*xf32>) -> index {
  // expected-error @+1 {{failed to bufferize op}}
  %r = tensor.rank %t : tensor<*xf32>
  return %r : index
}

// -----

// expected-error @+2 {{could not infer memory space for result #0}}
// expected-error @+1 {{failed to bufferize op}}
func.func @unranked_tensor_result(%t: tensor<5xf32>) -> tensor<*xf32> {
  %0 = tensor.cast %t : tensor<5xf32> to tensor<*xf32>
  return %0 : tensor<*xf32>
}
