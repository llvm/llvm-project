// RUN: mlir-opt %s --transform-interpreter --split-input-file | FileCheck %s

//-----------------------------------------------------------------------------
// [Pattern: RemoveMaskFromContractionOp]
//-----------------------------------------------------------------------------
// CHECK-LABEL: @matmul_masked
// CHECK: %[[RES:.*]] = vector.contract
// CHECK: return %[[RES]] 
func.func @matmul_masked( %A: vector<2x4xf32>, %B: vector<4x3xf32>, %C: vector<2x3xf32>, %mask: vector<2x3x4xi1>) -> vector<2x3xf32> {
  %result = vector.mask %mask { vector.contract { indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                                                                   affine_map<(m, n, k) -> (k, n)>,
                                                                   affine_map<(m, n, k) -> (m, n)>],
                                                  iterator_types = ["parallel", "parallel", "reduction"],
                                                  kind = #vector.kind<add>}
                                                %A, %B, %C : vector<2x4xf32>, vector<4x3xf32> into vector<2x3xf32>
  } : vector<2x3x4xi1> -> vector<2x3xf32>

  return %result : vector<2x3xf32>
}

// ============================================================================
//  TD sequence
// ============================================================================
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root : !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.vector.remove_masks_from_compute_ops
    } : !transform.op<"func.func">

    transform.yield
  }
}
