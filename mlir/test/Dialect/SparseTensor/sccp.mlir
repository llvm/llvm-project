// RUN: mlir-opt %s --sccp | FileCheck %s

#Vec = #sparse_tensor.encoding<{
  map = (i) -> (i : compressed)
}>

// The yielded value depends on the previous iteration, so SCCP must not fold
// the loop result to the constant initial value.

// CHECK-LABEL: func.func @count_nnz(
// CHECK:         %[[RES:.*]] = sparse_tensor.iterate
// CHECK:           arith.addi
// CHECK:           sparse_tensor.yield
// CHECK:         return %[[RES]] : i64
func.func @count_nnz(%sp: tensor<5xi32, #Vec>) -> i64 {
  %space = sparse_tensor.extract_iteration_space %sp lvls = 0
      : tensor<5xi32, #Vec> -> !sparse_tensor.iter_space<#Vec, lvls = 0>
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %res = sparse_tensor.iterate %it in %space at(%coord) iter_args(%acc = %c0)
      : !sparse_tensor.iter_space<#Vec, lvls = 0> -> i64 {
    %next = arith.addi %acc, %c1 : i64
    sparse_tensor.yield %next : i64
  }
  return %res : i64
}

// The loop yields its iteration argument unchanged, so the result is the
// initial constant on every path and SCCP may fold it.

// CHECK-LABEL: func.func @yield_init(
// CHECK:         %[[C0:.*]] = arith.constant 0 : i64
// CHECK:         return %[[C0]] : i64
func.func @yield_init(%sp: tensor<5xi32, #Vec>) -> i64 {
  %space = sparse_tensor.extract_iteration_space %sp lvls = 0
      : tensor<5xi32, #Vec> -> !sparse_tensor.iter_space<#Vec, lvls = 0>
  %c0 = arith.constant 0 : i64
  %res = sparse_tensor.iterate %it in %space at(%coord) iter_args(%acc = %c0)
      : !sparse_tensor.iter_space<#Vec, lvls = 0> -> i64 {
    sparse_tensor.yield %acc : i64
  }
  return %res : i64
}
