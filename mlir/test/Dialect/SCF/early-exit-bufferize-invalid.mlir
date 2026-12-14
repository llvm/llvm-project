// RUN: mlir-opt %s -one-shot-bufferize="allow-unknown-ops bufferize-function-boundaries" -split-input-file -verify-diagnostics | FileCheck %s

func.func @both_branches_break(%cond: i1) {
  scf.loop token(%token) {
    // expected-error @+1 {{failed to bufferize op}}
    %r = scf.if %cond -> tensor<5xf32> {
      scf.break [%token]
    } else {
      scf.break [%token]
    }
    "test.use"(%r) : (tensor<5xf32>) -> ()
    scf.break [%token]
  }
  return
}

// -----

// A yielding branch with the same result type does bufferize successfully.
// CHECK-LABEL: func.func @yielding_sibling(
// CHECK: scf.if
// CHECK-NOT: tensor<
// CHECK: scf.yield
// CHECK: return
func.func @yielding_sibling(%cond: i1, %x: tensor<5xf32>) -> tensor<5xf32> {
  %r = scf.if %cond -> tensor<5xf32> {
    scf.yield %x : tensor<5xf32>
  } else {
    scf.yield %x : tensor<5xf32>
  }
  return %r : tensor<5xf32>
}
