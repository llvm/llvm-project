// RUN: mlir-opt %s --transform-interpreter --split-input-file | FileCheck %s

func.func @select_single_i1_vector(%cond : i1) -> vector<1xi1> {
  %true = arith.constant dense<true> : vector<1xi1>
  %false = arith.constant dense<false> : vector<1xi1>
  %select = arith.select %cond, %true, %false : i1, vector<1xi1>
  return %select : vector<1xi1>
}

// Regression test for https://github.com/llvm/llvm-project/issues/252336.
// MaterializeTransferMask emits / updates `vector.mask` for OOB transfers,
// without inserting helpers into an existing mask region.
// `vector.create_mask` is further lowered by VectorCreateMaskOpConversion in
// the same pattern set.
func.func @oob_transfer_write(
    %mem: memref<?xf32>, %idx: index, %value: vector<4xf32>) {
  vector.transfer_write %value, %mem[%idx] {in_bounds = [false]}
    : vector<4xf32>, memref<?xf32>
  return
}

func.func @masked_oob_transfer_write(
    %mem: memref<?xf32>, %idx: index, %value: vector<4xf32>,
    %mask: vector<4xi1>) {
  vector.mask %mask {
    vector.transfer_write %value, %mem[%idx] {in_bounds = [false]}
      : vector<4xf32>, memref<?xf32>
  } : vector<4xi1>
  return
}

func.func @masked_oob_transfer_read_passthru(
    %mem: memref<?xf32>, %idx: index, %pad: f32,
    %mask: vector<4xi1>, %passthru: vector<4xf32>) -> vector<4xf32> {
  %0 = vector.mask %mask, %passthru {
    %1 = vector.transfer_read %mem[%idx], %pad {in_bounds = [false]}
      : memref<?xf32>, vector<4xf32>
    vector.yield %1 : vector<4xf32>
  } : vector<4xi1> -> vector<4xf32>
  return %0 : vector<4xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root : !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.op<"func.func">
    transform.apply_patterns to %func_op {
      transform.apply_patterns.vector.materialize_masks
    } : !transform.op<"func.func">
    transform.yield
  }
}

// CHECK-LABEL: func @select_single_i1_vector
// CHECK-SAME: %[[COND:.*]]: i1
// CHECK:      %[[BCAST:.*]] = vector.broadcast %[[COND]] : i1 to vector<1xi1>
// CHECK:      return %[[BCAST]] : vector<1xi1>

// CHECK-LABEL: func @oob_transfer_write
// CHECK-SAME: %[[MEM:.*]]: memref<?xf32>, %[[IDX:.*]]: index, %[[VALUE:.*]]: vector<4xf32>
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[DIM:.*]] = memref.dim %[[MEM]], %[[C0]]
// CHECK: %[[BOUNDS_SZ:.*]] = arith.subi %[[DIM]], %[[IDX]]
// CHECK: %[[BOUNDS:.*]] = arith.cmpi sgt
// CHECK: vector.mask %[[BOUNDS]] {
// CHECK:   vector.transfer_write %[[VALUE]], %[[MEM]][%[[IDX]]] {in_bounds = [true]}
// CHECK: } : vector<4xi1>

// CHECK-LABEL: func @masked_oob_transfer_write
// CHECK-SAME: %[[MEM:.*]]: memref<?xf32>, %[[IDX:.*]]: index, %[[VALUE:.*]]: vector<4xf32>, %[[MASK:.*]]: vector<4xi1>
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[DIM:.*]] = memref.dim %[[MEM]], %[[C0]]
// CHECK: %[[BOUNDS_SZ:.*]] = arith.subi %[[DIM]], %[[IDX]]
// CHECK: %[[BOUNDS:.*]] = arith.cmpi sgt
// CHECK: %[[NEW_MASK:.*]] = arith.andi %[[BOUNDS]], %[[MASK]]
// CHECK: vector.mask %[[NEW_MASK]] {
// CHECK:   vector.transfer_write %[[VALUE]], %[[MEM]][%[[IDX]]] {in_bounds = [true]}
// CHECK: } : vector<4xi1>

// CHECK-LABEL: func @masked_oob_transfer_read_passthru
// CHECK-SAME: %[[MEM:.*]]: memref<?xf32>, %[[IDX:.*]]: index, %[[PAD:.*]]: f32, %[[MASK:.*]]: vector<4xi1>, %[[PASSTHRU:.*]]: vector<4xf32>
// CHECK-NOT: memref.dim
// CHECK: vector.mask %[[MASK]], %[[PASSTHRU]] {
// CHECK:   vector.transfer_read %[[MEM]][%[[IDX]]], %[[PAD]]
// CHECK-SAME: memref<?xf32>, vector<4xf32>
// CHECK: } : vector<4xi1> -> vector<4xf32>
