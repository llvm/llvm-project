// RUN: mlir-opt %s --transform-interpreter --split-input-file | FileCheck %s

func.func @select_single_i1_vector(%cond : i1) -> vector<1xi1> {
  %true = arith.constant dense<true> : vector<1xi1>
  %false = arith.constant dense<false> : vector<1xi1>
  %select = arith.select %cond, %true, %false : i1, vector<1xi1>
  return %select : vector<1xi1>
}

// Regression test for https://github.com/llvm/llvm-project/issues/252336.
// MaterializeTransferMask must not insert helpers into a vector.mask region.
func.func @masked_oob_transfer_write(
    %mem: memref<1xf32>, %idx: index, %value: vector<1xf32>,
    %mask: vector<1xi1>) {
  vector.mask %mask {
    vector.transfer_write %value, %mem[%idx] {in_bounds = [false]}
      : vector<1xf32>, memref<1xf32>
  } : vector<1xi1>
  return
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

// CHECK-LABEL: func @masked_oob_transfer_write
// CHECK-SAME: %[[MEM:.*]]: memref<1xf32>, %[[IDX:.*]]: index, %[[VALUE:.*]]: vector<1xf32>, %[[MASK:.*]]: vector<1xi1>
//   CHECK-NOT: arith.subi
//   CHECK-NOT: vector.create_mask
//       CHECK: vector.mask %[[MASK]] {
//  CHECK-SAME:   vector.transfer_write %[[VALUE]], %[[MEM]][%[[IDX]]]
//  CHECK-SAME: } : vector<1xi1>
