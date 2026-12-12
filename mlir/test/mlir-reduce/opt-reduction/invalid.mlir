// UNSUPPORTED: system-windows
// RUN: not mlir-reduce %s -opt-reduction-pass='opt-pass=one-shot-bufferize test=%S/../script/true.sh' 2>&1 | FileCheck %s

// When the pipeline fails, the error is reported on one line and the cloned
// module is destroyed. one-shot-bufferize fails on an op it can't bufferize.

// CHECK: error: failed to run pass pipeline

func.func @f(%t: tensor<4xf32>) -> tensor<4xf32> {
  %0 = arith.addf %t, %t : tensor<4xf32>
  return %0 : tensor<4xf32>
}