// RUN: mlir-opt %s -transform-interpreter -mlir-print-debuginfo \
// RUN:   -mlir-print-local-scope | FileCheck %s

// A write takes its value's location, or the op's if the value has none.
// CHECK-LABEL: func.func @write_locations
// CHECK:         vector.transfer_write {{.*}} loc("exp.py":2:2)
// CHECK:         vector.transfer_write {{.*}} loc("generic.py":3:3)
func.func @write_locations(%in: memref<4x8xf32>, %out0: memref<4x8xf32>,
                           %out1: memref<4x8xf32>) {
  %one = arith.constant 1.0 : f32 loc(unknown)
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                                   affine_map<(d0, d1) -> (d0, d1)>,
                                   affine_map<(d0, d1) -> (d0, d1)>],
                  iterator_types = ["parallel", "parallel"]}
      ins(%in : memref<4x8xf32>)
      outs(%out0, %out1 : memref<4x8xf32>, memref<4x8xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %e = math.exp %a : f32 loc("exp.py":2:2)
    linalg.yield %e, %one : f32, f32
  } loc("generic.py":3:3)
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["func.func"]} in %arg1
      : (!transform.any_op) -> !transform.any_op
    %1 = transform.structured.vectorize_children_and_apply_patterns %0
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
