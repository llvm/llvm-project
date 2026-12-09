// RUN: mlir-opt %s -one-shot-bufferize="allow-unknown-ops bufferize-function-boundaries" -split-input-file | FileCheck %s

// A break carries a token before its payload. Only yields contribute aliases
// and buffer types for an if result.
// CHECK-LABEL: func.func @break_then(
// CHECK-SAME: %[[COND:.*]]: i1, %[[INPUT:.*]]: memref<5xf32
// CHECK: scf.if %[[COND]] -> (memref<5xf32
// CHECK: scf.break
// CHECK: } else {
// CHECK: scf.yield %[[INPUT]] : memref<5xf32
func.func @break_then(%cond: i1, %input: tensor<5xf32>) {
  scf.loop token(%token) {
    %r = scf.if %cond -> tensor<5xf32> {
      scf.break [%token]
    } else {
      scf.yield %input : tensor<5xf32>
    }
    "test.use"(%r) : (tensor<5xf32>) -> ()
    scf.break [%token]
  }
  return
}

// -----

// CHECK-LABEL: func.func @break_else(
// CHECK-SAME: %[[COND:.*]]: i1, %[[INPUT:.*]]: memref<5xf32
// CHECK: scf.if %[[COND]] -> (memref<5xf32
// CHECK: scf.yield %[[INPUT]] : memref<5xf32
// CHECK: } else {
// CHECK: scf.break
func.func @break_else(%cond: i1, %input: tensor<5xf32>) {
  scf.loop token(%token) {
    %r = scf.if %cond -> tensor<5xf32> {
      scf.yield %input : tensor<5xf32>
    } else {
      scf.break [%token]
    }
    "test.use"(%r) : (tensor<5xf32>) -> ()
    scf.break [%token]
  }
  return
}

// -----

func.func private @cond() -> i1

// The loop body executes repeatedly, so writing to the loop-invariant tensor
// %t1 must not be done in place: later iterations read the original contents.
// CHECK-LABEL: func.func @write_to_invariant_tensor(
// CHECK: scf.loop token
// CHECK: memref.alloc
// CHECK: memref.copy
// CHECK: memref.store
func.func @write_to_invariant_tensor(%i: index, %j: index, %g: f32) -> f32 {
  %t = tensor.empty() : tensor<4xf32>
  %t1 = linalg.fill ins(%g : f32) outs(%t : tensor<4xf32>) -> tensor<4xf32>
  %r = scf.loop token(%o) iter_args(%acc = %g) : f32 -> f32 {
    %e = tensor.extract %t1[%i] : tensor<4xf32>
    %s = arith.addf %e, %acc : f32
    %w = tensor.insert %s into %t1[%i] : tensor<4xf32>
    %x = tensor.extract %w[%j] : tensor<4xf32>
    %c = func.call @cond() : () -> i1
    scf.if %c {
      scf.break [%o] %x : f32
    }
    scf.continue [%o] %x : f32
  }
  return %r : f32
}
