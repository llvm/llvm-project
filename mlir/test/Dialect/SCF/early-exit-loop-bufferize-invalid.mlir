// RUN: mlir-opt %s -one-shot-bufferize="bufferize-function-boundaries" -verify-diagnostics

// scf.loop has no BufferizableOpInterface yet. Tensor iter_args, results, and
// break/continue payloads must not silently pass through one-shot bufferization.
func.func @tensor_loop(%init: tensor<5xf32>, %cond: i1) -> tensor<5xf32> {
  // expected-error @+1 {{op was not bufferized}}
  %result = scf.loop token(%loop) iter_args(%arg = %init) : tensor<5xf32> -> tensor<5xf32> {
    scf.if %cond {
      scf.break [%loop] %arg : tensor<5xf32>
    }
    scf.continue [%loop] %arg : tensor<5xf32>
  }
  return %result : tensor<5xf32>
}
