// RUN: mlir-opt %s -test-one-shot-module-bufferize="cannot-infer-memory-space-for-test-tensors" -split-input-file -verify-diagnostics

// Function boundaries ask defaultMemorySpaceFn about custom tensor types, not
// only about builtin tensors. The memory space cannot be inferred for test
// tensors, while builtin tensors get the default memory space.

// expected-error @+2 {{could not infer memory space for argument #1}}
// expected-error @+1 {{failed to bufferize op}}
func.func @test_tensor_arg(%b: tensor<4xf64>, %t: !test.test_tensor<[4], f64>)
    -> !test.test_tensor<[4], f64> {
  return %t : !test.test_tensor<[4], f64>
}

// -----

// expected-error @+2 {{could not infer memory space for result #0}}
// expected-error @+1 {{failed to bufferize op}}
func.func @test_tensor_result() -> !test.test_tensor<[4], f64> {
  %0 = "test.create_tensor_op"() : () -> !test.test_tensor<[4], f64>
  return %0 : !test.test_tensor<[4], f64>
}

// -----

// expected-error @+2 {{could not infer memory space for argument #0}}
// expected-error @+1 {{failed to bufferize op}}
func.func private @test_tensor_arg_declaration(!test.test_tensor<[4], f64>)

// -----

// expected-error @+2 {{could not infer memory space for result #1}}
// expected-error @+1 {{failed to bufferize op}}
func.func private @test_tensor_result_declaration()
    -> (tensor<4xf64>, !test.test_tensor<[4], f64>)
