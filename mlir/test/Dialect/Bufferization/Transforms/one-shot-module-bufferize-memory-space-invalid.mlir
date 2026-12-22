// RUN: mlir-opt %s -one-shot-bufferize="must-infer-memory-space bufferize-function-boundaries" -split-input-file -verify-diagnostics

// expected-error @+2 {{could not infer memory space for argument #1}}
// expected-error @+1 {{failed to bufferize op}}
func.func @tensor_arg(%i: index, %t: tensor<5xf32>) -> tensor<5xf32> {
  return %t : tensor<5xf32>
}

// -----

// expected-error @+2 {{could not infer memory space for argument #0}}
// expected-error @+1 {{failed to bufferize op}}
func.func private @tensor_arg_declaration(tensor<5xf32>)

// -----

// expected-error @+2 {{could not infer memory space for result #1}}
// expected-error @+1 {{failed to bufferize op}}
func.func private @tensor_result_declaration() -> (index, tensor<5xf32>)

// -----

// With mutual recursion, @a is bufferized before its callee @b, so the call
// computes the result type from @b's tensor signature.
func.func @a() -> tensor<5xf32> {
  // expected-error @+1 {{failed to bufferize op}}
  %0:2 = call @b() : () -> (index, tensor<5xf32>)
  return %0#1 : tensor<5xf32>
}

// expected-error @+1 {{could not infer memory space for result #1}}
func.func @b() -> (index, tensor<5xf32>) {
  %c0 = arith.constant 0 : index
  %0 = call @a() : () -> tensor<5xf32>
  return %c0, %0 : index, tensor<5xf32>
}
