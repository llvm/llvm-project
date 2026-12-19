// RUN: mlir-opt %s -transform-interpreter -cse -split-input-file | FileCheck %s

!vecA = vector<1x16x16x4xi8>
!vecB = vector<1x16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<1x32x16x4xi8>
!memrefB = memref<1x16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @brgemm_int8(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @brgemm_int8
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: x86.amx.tile_muli
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x16x4xi8>
!memrefB = memref<16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @matmul_int8(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @matmul_int8
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: x86.amx.tile_muli
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The indices (i, vnni_index) of the two innermost dims of the operands map to
// i * vnni + vnni_index in the collapsed buffers.

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x32x4xi8>
!memrefB = memref<32x32x4xi8>
!memrefC = memref<16x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @matmul_int8_vnni_offsets(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c16, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c16, %c16, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c16], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c16] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @matmul_int8_vnni_offsets
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG: %[[C64:.+]] = arith.constant 64 : index
// CHECK-DAG: %[[LHS:.+]] = memref.collapse_shape %arg0 {{\[}}[0], [1, 2]]
// CHECK-DAG: %[[RHS:.+]] = memref.collapse_shape %arg1 {{\[}}[0], [1, 2]]
// CHECK: x86.amx.tile_load %[[LHS]][%[[C0]], %[[C64]]] {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load %[[RHS]][%[[C16]], %[[C64]]] {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load %arg2[%[[C0]], %[[C16]]] {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: x86.amx.tile_muli
// CHECK: vector.transfer_write %{{.+}}, %arg2[%[[C0]], %[[C16]]]
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The innermost dim of the VNNI operand buffers must be the static VNNI factor.

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x32x?xi8>
!memrefB = memref<32x32x4xi8>
!memrefC = memref<16x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_matmul_int8_dynamic_vnni_dim(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 {in_bounds = [true, true, true]} :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_matmul_int8_dynamic_vnni_dim
// CHECK-NOT: x86.amx
// CHECK: vector.contract

!memrefBWide = memref<32x32x8xi8>
func.func @negative_matmul_int8_wide_vnni_dim(
  %arg0: !memrefB, %arg1: !memrefBWide, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefB, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefBWide, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_matmul_int8_wide_vnni_dim
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_matmul_int8_vnni_offset(
  %arg0: !memrefB, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.load %arg0[%c0, %c0, %c1] : !memrefB, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_matmul_int8_vnni_offset
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x2xbf16>
!vecB = vector<1x16x16x2xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x2xbf16>
!memrefB = memref<1x16x32x2xbf16>
!memrefC = memref<32x32xf32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @brgemm_bf16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @brgemm_bf16
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x2xbf16>
!vecB = vector<1x16x16x2xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x2xbf16>
!memrefB = memref<1x16x32x2xbf16>
!memrefC = memref<32x32xf32>
!memrefO = memref<32x32xbf16>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @brgemm_bf16_epilogue(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC, %arg3: !memrefO) -> !memrefO
{
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<16x16xbf16>
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  %5 = arith.truncf %4 : vector<16x16xf32> to vector<16x16xbf16>
  %6 = arith.cmpf ugt, %5, %cst : vector<16x16xbf16>
  %7 = arith.select %6, %5, %cst : vector<16x16xi1>, vector<16x16xbf16>
  vector.transfer_write %7, %arg3[%c0, %c0] : vector<16x16xbf16>, !memrefO

  return %arg3 : !memrefO
}

// CHECK-LABEL: @brgemm_bf16_epilogue
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: arith.select
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x2xbf16>
!vecB = vector<1x16x16x2xbf16>
!vecC = vector<1x16x16xf32>
!memrefA = memref<1x32x16x2xbf16>
!memrefB = memref<1x16x32x2xbf16>
!memrefC = memref<1x32x32xf32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d2)>
func.func @batch_matmul_bf16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["parallel", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @batch_matmul_bf16
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x4xf8E5M2>
!vecB = vector<1x16x16x4xf8E5M2>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x4xf8E5M2>
!memrefB = memref<1x16x32x4xf8E5M2>
!memrefC = memref<32x32xf32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @brgemm_f8E5M2(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : f8E5M2
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @brgemm_f8E5M2
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xf8E5M2>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xf8E5M2>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x64xi8>
!vecB = vector<64x16xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x64xi8>
!memrefB = memref<64x32xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>
func.func @online_packing_int8(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %bias = arith.constant dense<13> : !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  %5 = arith.addi %4, %bias : !vecC

  vector.transfer_write %5, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @online_packing_int8
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: scf.for
// CHECK: vector.shuffle{{.*}}[0, 16, 32, 48, 1, 17, 33, 49, 2, 18, 34, 50, 3, 19, 35, 51, 4, 20, 36, 52, 5, 21, 37, 53, 6, 22, 38, 54, 7, 23, 39, 55] : vector<32xi8>, vector<32xi8>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 24, 40, 56, 9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59, 12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63] : vector<32xi8>, vector<32xi8>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: x86.amx.tile_muli
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: vector.transfer_read
// CHECK: arith.addi
// CHECK: vector.transfer_write
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x32xbf16>
!vecB = vector<1x32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x32xbf16>
!memrefB = memref<1x32x32xbf16>
!memrefC = memref<32x32xf32>
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @online_packing_bf16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @online_packing_bf16
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: scf.for
// CHECK: vector.shuffle{{.*}}[0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23] : vector<16xbf16>, vector<16xbf16>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31] : vector<16xbf16>, vector<16xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The RHS read drops a leading dim of its buffer and starts at non-zero
// offsets: the packing subview covers the read's offsets, and the packing loads
// index it from zero.

!vecA = vector<16x32xbf16>
!vecB = vector<32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<32x32xbf16>
!memrefB = memref<2x32x32xbf16>
!memrefC = memref<32x32xf32>
#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>
func.func @online_packing_bf16_rank_reducing_rhs(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c1, %c0, %c16], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @online_packing_bf16_rank_reducing_rhs
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK: %[[SUBVIEW:.+]] = memref.subview %arg1[%[[C1]], %[[C0]], %[[C16]]] [1, 32, 16] [1, 1, 1]
// CHECK: scf.for %[[IV:.+]] = %[[C0]]
// CHECK: vector.load %[[SUBVIEW]][%[[C0]], %[[IV]], %[[C0]]]
// CHECK: vector.load %[[SUBVIEW]][%[[C0]], %{{.+}}, %[[C0]]]
// CHECK: x86.amx.tile_mulf
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<1x16x16x2xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x2xbf16, strided<[8192, 128, 2, 1], offset: ?>>
!memrefB = memref<1x16x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d2, d3)>

func.func @brgemm_bf16_loop(%arg0: memref<16x64x64x2xbf16>, %arg1: memref<16x64x128x2xbf16>, %arg2: memref<64x128xf32>) -> memref<64x128xf32>  {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index

  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC

      %6:4 = scf.for %arg5 = %c0 to %c16 step %c1 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c16 iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9) -> (!vecC, !vecC, !vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10, 0] [1, 32, 16, 2] [1, 1, 1, 1] :
                memref<16x64x64x2xbf16> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0] [1, 16, 32, 2] [1, 1, 1, 1] :
                memref<16x64x128x2xbf16> to !memrefB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefA, !vecAB
          %9 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefB, !vecAB

          %10 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %9, %arg11 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefB, !vecAB
          %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %11, %arg12 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %13 = vector.transfer_read %subview_0[%c0, %c16, %c0, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefA, !vecAB
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %13, %9, %arg13 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %13, %11, %arg14 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          scf.yield %10, %12, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }

      vector.transfer_write %6#3, %subview[%c16, %c16] {in_bounds = [true, true]} :
        !vecC, !memrefC
      vector.transfer_write %6#2, %subview[%c16, %c0] {in_bounds = [true, true]} :
        !vecC, !memrefC
      vector.transfer_write %6#1, %subview[%c0, %c16] {in_bounds = [true, true]} :
        !vecC, !memrefC
      vector.transfer_write %6#0, %subview[%c0, %c0] {in_bounds = [true, true]} :
        !vecC, !memrefC
    }
  }

  return %arg2 : memref<64x128xf32>
}

// CHECK-LABEL: @brgemm_bf16_loop
// CHECK-COUNT-2: scf.for
// CHECK-COUNT-4: x86.amx.tile_load {{.*}} : memref<32x32xf32, strided<[128, 1], offset: ?>> into !x86.amx.tile<16x16xf32>
// CHECK-COUNT-2: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK-DAG: x86.amx.tile_load
// CHECK-DAG: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: x86.amx.tile_zero
// CHECK-COUNT-4: x86.amx.tile_store {{.*}} : memref<32x32xf32, strided<[128, 1], offset: ?>>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.transfer_write
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @Cano_Opt_Removed_M_N_K_loops_pattern(%arg0: memref<16x32x32xbf16>, %arg1: memref<16x32x32xbf16>, %arg2: memref<32x32xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c1 = arith.constant 1 : index
  %2 = vector.transfer_read %arg2[%c0, %c0], %0 : memref<32x32xf32>, vector<16x16xf32>
  %3 = vector.transfer_read %arg2[%c0, %c16], %0 : memref<32x32xf32>, vector<16x16xf32>
  %4 = vector.transfer_read %arg2[%c16, %c0], %0 : memref<32x32xf32>, vector<16x16xf32>
  %5 = vector.transfer_read %arg2[%c16, %c16], %0 : memref<32x32xf32>, vector<16x16xf32>
  %6:4 = scf.for %arg3 = %c0 to %c16 step %c1 iter_args(%arg4 = %2, %arg5 = %3, %arg6 = %4, %arg7 = %5) -> (vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>) {
    %subview = memref.subview %arg0[%arg3, 0, 0] [1, 32, 32] [1, 1, 1] : memref<16x32x32xbf16> to memref<1x32x32xbf16, strided<[1024, 32, 1], offset: ?>>
    %subview_0 = memref.subview %arg1[%arg3, 0, 0] [1, 32, 32] [1, 1, 1] : memref<16x32x32xbf16> to memref<1x32x32xbf16, strided<[1024, 32, 1], offset: ?>>
    %7 = vector.transfer_read %subview[%c0, %c0, %c0], %1 : memref<1x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, vector<1x16x32xbf16>
    %8 = vector.transfer_read %subview[%c0, %c16, %c0], %1 : memref<1x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, vector<1x16x32xbf16>
    %9 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 : memref<1x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, vector<1x32x16xbf16>
    %10 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1 : memref<1x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, vector<1x32x16xbf16>
    %11 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>} %7, %9, %arg4 {unroll_shape = array<i64: 1, 16, 16, 32>} : vector<1x16x32xbf16>, vector<1x32x16xbf16> into vector<16x16xf32>
    %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>} %7, %10, %arg5 {unroll_shape = array<i64: 1, 16, 16, 32>} : vector<1x16x32xbf16>, vector<1x32x16xbf16> into vector<16x16xf32>
    %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>} %8, %9, %arg6 {unroll_shape = array<i64: 1, 16, 16, 32>} : vector<1x16x32xbf16>, vector<1x32x16xbf16> into vector<16x16xf32>
    %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>} %8, %10, %arg7 {unroll_shape = array<i64: 1, 16, 16, 32>} : vector<1x16x32xbf16>, vector<1x32x16xbf16> into vector<16x16xf32>
    scf.yield %11, %12, %13, %14 : vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
  }
  vector.transfer_write %6#3, %arg2[%c16, %c16] : vector<16x16xf32>, memref<32x32xf32>
  vector.transfer_write %6#2, %arg2[%c16, %c0] : vector<16x16xf32>, memref<32x32xf32>
  vector.transfer_write %6#1, %arg2[%c0, %c16] : vector<16x16xf32>, memref<32x32xf32>
  vector.transfer_write %6#0, %arg2[%c0, %c0] : vector<16x16xf32>, memref<32x32xf32>
  return
}

// CHECK-LABEL: @Cano_Opt_Removed_M_N_K_loops_pattern
// CHECK-2: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-4: x86.amx.tile_load
// CHECK-4: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract


module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop(%arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop
// CHECK-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-3: x86.amx.tile_load
// CHECK-2: x86.amx.tile_muli
// CHECK: scf.yield {{.*}} !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xi32>, vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The indices (i, vnni_index) of the two innermost dims of the operands map to
// i * vnni + vnni_index in the collapsed buffers.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x32x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_vnni_offsets(%arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c32 step %c16 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop_vnni_offsets
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C64:.+]] = arith.constant 64 : index
// CHECK-DAG: %[[LHS:.+]] = memref.collapse_shape %{{.+}} {{\[}}[0], [1, 2]] : memref<16x32x4xi8, strided<[256, 4, 1], offset: ?>> into memref<16x128xi8
// CHECK-DAG: %[[RHS:.+]] = memref.collapse_shape %{{.+}} {{\[}}[0], [1, 2]] : memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>> into memref<16x128xi8
// CHECK: x86.amx.tile_load %[[LHS]][%[[C0]], %[[C64]]] {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_load %[[RHS]][%[[C0]], %[[C0]]] {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_muli
// CHECK: x86.amx.tile_load %[[RHS]][%[[C0]], %[[C64]]] {{.*}} !x86.amx.tile<16x64xi8>
// CHECK: x86.amx.tile_muli
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// All the contractions in the loop must read whole VNNI groups.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x32x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @negative_matmul_int8_loop_vnni_offset(%arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c32 step %c16 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c1], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @negative_matmul_int8_loop_vnni_offset
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<16x16x2xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<16x32x2xbf16, strided<[128, 2, 1], offset: ?>>
!memrefB = memref<16x32x2xbf16, strided<[256, 2, 1], offset: ?>>
!memrefC = memref<16x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_bf16_loop_vnni_offsets(%arg0: memref<64x64x2xbf16>, %arg1: memref<64x128x2xbf16>, %arg2: memref<64x128xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c32 step %c16 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 32, 2] [1, 1, 1] :
                memref<64x64x2xbf16> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 2] [1, 1, 1] :
                memref<64x128x2xbf16> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_bf16_loop_vnni_offsets
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C32:.+]] = arith.constant 32 : index
// CHECK-DAG: %[[LHS:.+]] = memref.collapse_shape %{{.+}} {{\[}}[0], [1, 2]] : memref<16x32x2xbf16, strided<[128, 2, 1], offset: ?>> into memref<16x64xbf16
// CHECK-DAG: %[[RHS:.+]] = memref.collapse_shape %{{.+}} {{\[}}[0], [1, 2]] : memref<16x32x2xbf16, strided<[256, 2, 1], offset: ?>> into memref<16x64xbf16
// CHECK: x86.amx.tile_load %[[LHS]][%[[C0]], %[[C32]]] {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_load %[[RHS]][%[[C0]], %[[C0]]] {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_load %[[RHS]][%[[C0]], %[[C32]]] {{.*}} !x86.amx.tile<16x32xbf16>
// CHECK: x86.amx.tile_mulf
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_cst_acc(%arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>) {
  %cst = arith.constant dense<0> : vector<16x16xi32>
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %cst, %arg7 = %cst) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      %5 = arith.addi %4#1, %3 : vector<16x16xi32>
      vector.transfer_write %5, %subview[%c0, %c16] :
                !vecC, !memrefC
      %6 = arith.addi %4#0, %2 : vector<16x16xi32>
      vector.transfer_write %6, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop_cst_acc
// CHECK-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-3: x86.amx.tile_load
// CHECK-2: x86.amx.tile_muli
// CHECK: scf.yield {{.*}} !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xi32>, vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Zero-initialized VNNI contractions store a 1x3 tile grid directly to the
// output, preserving the destination of each contraction rather than using
// contraction order as the tile order in memory.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x48x4xi8, strided<[192, 4, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_zero_init_direct_store(%lhs: memref<16x64x4xi8>, %rhs: memref<64x48x4xi8>, %out: memref<16x48xi32>) {
  %zero = arith.constant dense<0> : !vecC
  %padding = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %tiles:3 = scf.for %k = %c0 to %c64 step %c16 iter_args(%acc0 = %zero, %acc1 = %zero, %acc2 = %zero) -> (!vecC, !vecC, !vecC) {
    %lhs_tile = memref.subview %lhs[0, %k, 0] [16, 16, 4] [1, 1, 1] :
            memref<16x64x4xi8> to !memrefA
    %rhs_tiles = memref.subview %rhs[%k, 0, 0] [16, 48, 4] [1, 1, 1] :
            memref<64x48x4xi8> to !memrefB
    %a = vector.transfer_read %lhs_tile[%c0, %c0, %c0], %padding :
            !memrefA, !vecAB
    %b0 = vector.transfer_read %rhs_tiles[%c0, %c16, %c0], %padding :
            !memrefB, !vecAB
    %b1 = vector.transfer_read %rhs_tiles[%c0, %c32, %c0], %padding :
            !memrefB, !vecAB
    %b2 = vector.transfer_read %rhs_tiles[%c0, %c0, %c0], %padding :
            !memrefB, !vecAB

    %res0 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
            ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %a, %b0, %acc0 : !vecAB, !vecAB into !vecC
    %res1 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
            ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %a, %b1, %acc1 : !vecAB, !vecAB into !vecC
    %res2 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
            ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %a, %b2, %acc2 : !vecAB, !vecAB into !vecC

    scf.yield %res0, %res1, %res2 : !vecC, !vecC, !vecC
  }

  vector.transfer_write %tiles#0, %out[%c0, %c16] :
          !vecC, memref<16x48xi32>
  vector.transfer_write %tiles#1, %out[%c0, %c32] :
          !vecC, memref<16x48xi32>
  vector.transfer_write %tiles#2, %out[%c0, %c0] :
          !vecC, memref<16x48xi32>

  return
}

// CHECK-LABEL: @matmul_int8_loop_zero_init_direct_store(
// CHECK-SAME: %[[LHS:[^:]+]]: memref<16x64x4xi8>, %[[RHS:[^:]+]]: memref<64x48x4xi8>, %[[OUT:[^:]+]]: memref<16x48xi32>
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG: %[[C32:.+]] = arith.constant 32 : index
// CHECK-NOT: memref.alloca
// CHECK-COUNT-3: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: %[[TILES:.+]]:3 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-COUNT-3: x86.amx.tile_muli
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK-NEXT: }
// CHECK-NEXT: x86.amx.tile_store %[[OUT]][%[[C0]], %[[C16]]], %[[TILES]]#0
// CHECK-NEXT: x86.amx.tile_store %[[OUT]][%[[C0]], %[[C32]]], %[[TILES]]#1
// CHECK-NEXT: x86.amx.tile_store %[[OUT]][%[[C0]], %[[C0]]], %[[TILES]]#2
// CHECK-NEXT: return
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The contraction results are carried through another loop before being
// written.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_result_through_loop(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC) {
  %cst = arith.constant dense<0> : vector<16x16xi32>
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %cst, %arg7 = %cst) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      %10:2 = scf.for %arg5 = %c0 to %c2 step %c1 iter_args(%arg6 = %4#0, %arg7 = %4#1) -> (!vecC, !vecC) {
        %11 = arith.addi %arg6, %bias : !vecC
        %12 = arith.addi %arg7, %bias : !vecC
        scf.yield %11, %12 : !vecC, !vecC
      }

      vector.transfer_write %10#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %10#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop_result_through_loop
// CHECK-COUNT-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: %[[TILES:.+]]:2 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: x86.amx.tile_store %[[BUF:.+]][%{{.+}}, %{{.+}}], %[[TILES]]#0
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %[[TILES]]#1
// CHECK: %[[RES0:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.+]] = vector.transfer_read %[[BUF]]
// CHECK: scf.for {{.*}} iter_args(%{{.+}} = %[[RES0]], %{{.+}} = %[[RES1]])
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The loop carrying the contraction results also carries other values, which
// are written to a different buffer.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_result_through_loop_extra_args(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC, %out: memref<16x16xi32>) {
  %cst = arith.constant dense<0> : vector<16x16xi32>
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %cst, %arg7 = %cst) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      %10:5 = scf.for %arg5 = %c0 to %c2 step %c1
          iter_args(%arg6 = %bias, %arg7 = %4#1, %arg8 = %bias, %arg9 = %4#0, %arg10 = %bias)
          -> (!vecC, !vecC, !vecC, !vecC, !vecC) {
        %11 = arith.addi %arg9, %arg6 : !vecC
        %12 = arith.addi %arg7, %arg6 : !vecC
        scf.yield %arg6, %12, %arg8, %11, %arg10 : !vecC, !vecC, !vecC, !vecC, !vecC
      }

      vector.transfer_write %10#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %10#3, %subview[%c0, %c0] :
                !vecC, !memrefC
      vector.transfer_write %10#0, %out[%c0, %c0] :
                !vecC, memref<16x16xi32>
      vector.transfer_write %10#2, %out[%c0, %c0] :
                !vecC, memref<16x16xi32>
      vector.transfer_write %10#4, %out[%c0, %c0] :
                !vecC, memref<16x16xi32>
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop_result_through_loop_extra_args
// CHECK: %[[TILES:.+]]:2 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: %[[BUF:.+]] = memref.alloca() : memref<32x16xi32>
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %[[TILES]]#0
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %[[TILES]]#1
// CHECK: %[[RES0:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.+]] = vector.transfer_read %[[BUF]]
// CHECK: scf.for {{.*}} iter_args(%{{.+}} = %{{.+}}, %{{.+}} = %[[RES1]], %{{.+}} = %{{.+}}, %{{.+}} = %[[RES0]], %{{.+}} = %{{.+}})
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The reduction loop accumulators are carried in by an enclosing loop.
// The carried values are added to the AMX results instead of reloading C.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_carried_acc(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %r:2 = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc0 = %2, %acc1 = %3) -> (!vecC, !vecC) {
        %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %acc0, %arg7 = %acc1) -> (!vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                  memref<64x64x4xi8> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                  memref<64x128x4xi8> to !memrefB
          %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                  !memrefA, !vecAB
          %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                  !memrefB, !vecAB
          %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                  !memrefB, !vecAB

          %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          scf.yield %8, %9 : !vecC, !vecC
        }

        %10 = arith.addi %4#0, %bias : !vecC
        %11 = arith.addi %4#1, %bias : !vecC
        scf.yield %10, %11 : !vecC, !vecC
      }

      vector.transfer_write %r#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %r#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop_carried_acc
// CHECK: scf.for {{.*}} iter_args(%[[ACC0:arg[0-9]+]] = %{{.+}}, %[[ACC1:arg[0-9]+]] = %{{.+}})
// CHECK-COUNT-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: %[[TILES:.+]]:2 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: x86.amx.tile_store %[[BUF:.+]][%{{.+}}, %{{.+}}], %[[TILES]]#0
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %[[TILES]]#1
// CHECK-NOT: vector.load
// CHECK: %[[RES0:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[SUM0:.+]] = arith.addi %[[RES0]], %[[ACC0]] : vector<16x16xi32>
// CHECK: %[[SUM1:.+]] = arith.addi %[[RES1]], %[[ACC1]] : vector<16x16xi32>
// CHECK: arith.addi %[[SUM0]], %{{.+}} : vector<16x16xi32>
// CHECK: arith.addi %[[SUM1]], %{{.+}} : vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The reduction loop accumulators with a unit batch dim are carried in by an
// enclosing loop.
// The carried values are reshaped and added to the AMX results.

!vecAB = vector<1x16x16x4xi8>
!vecC = vector<1x16x16xi32>
!memrefA = memref<1x16x16x4xi8, strided<[16384, 256, 4, 1], offset: ?>>
!memrefB = memref<1x16x32x4xi8, strided<[32768, 512, 4, 1], offset: ?>>
!memrefC = memref<1x16x32xi32, strided<[8192, 128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d3)>

func.func @batch_matmul_int8_loop_carried_acc(
    %arg0: memref<16x64x64x4xi8>, %arg1: memref<16x64x128x4xi8>, %arg2: memref<16x64x128xi32>,
    %bias: !vecC) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c16 step %c1 {

        %subview = memref.subview %arg2[%arg5, %arg3, %arg4] [1, 16, 32] [1, 1, 1] :
                memref<16x64x128xi32> to !memrefC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0 :
                !memrefC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0 :
                !memrefC, !vecC

        %r:2 = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc0 = %2, %acc1 = %3) -> (!vecC, !vecC) {
          %4:2 = scf.for %arg6 = %c0 to %c64 step %c16 iter_args(%arg7 = %acc0, %arg8 = %acc1) -> (!vecC, !vecC) {

            %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg6, 0] [1, 16, 16, 4] [1, 1, 1, 1] :
                    memref<16x64x64x4xi8> to !memrefA
            %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4, 0] [1, 16, 32, 4] [1, 1, 1, 1] :
                    memref<16x64x128x4xi8> to !memrefB
            %5 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 :
                    !memrefA, !vecAB
            %6 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1 :
                    !memrefB, !vecAB
            %7 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1 :
                    !memrefB, !vecAB

            %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                    ["parallel", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                    %5, %6, %arg7 {unroll_shape = array<i64: 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
            %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                    ["parallel", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                    %5, %7, %arg8 {unroll_shape = array<i64: 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

            scf.yield %8, %9 : !vecC, !vecC
          }

          %10 = arith.addi %4#0, %bias : !vecC
          %11 = arith.addi %4#1, %bias : !vecC
          scf.yield %10, %11 : !vecC, !vecC
        }

        vector.transfer_write %r#1, %subview[%c0, %c0, %c16] :
                !vecC, !memrefC
        vector.transfer_write %r#0, %subview[%c0, %c0, %c0] :
                !vecC, !memrefC
      }
    }
  }

  return
}

// CHECK-LABEL: @batch_matmul_int8_loop_carried_acc
// CHECK: scf.for {{.*}} iter_args(%[[ACC0:arg[0-9]+]] = %{{.+}}, %[[ACC1:arg[0-9]+]] = %{{.+}})
// CHECK-COUNT-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: %[[TILES:.+]]:2 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: x86.amx.tile_store %[[BUF:.+]][%{{.+}}, %{{.+}}], %[[TILES]]#0
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %[[TILES]]#1
// CHECK-NOT: vector.load
// CHECK: %[[RES0:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[CAST0:.+]] = vector.shape_cast %[[ACC0]] : vector<1x16x16xi32> to vector<16x16xi32>
// CHECK: arith.addi %[[RES0]], %[[CAST0]] : vector<16x16xi32>
// CHECK: %[[CAST1:.+]] = vector.shape_cast %[[ACC1]] : vector<1x16x16xi32> to vector<16x16xi32>
// CHECK: arith.addi %[[RES1]], %[[CAST1]] : vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The batch-reduce and K reduction loops are nested in a loop that carries in
// the accumulators, starting from zero.
// The carried values are added to the AMX results.

!vecAB = vector<1x16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<1x16x16x4xi8, strided<[16384, 256, 4, 1], offset: ?>>
!memrefB = memref<1x16x32x4xi8, strided<[32768, 512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d2, d3)>

func.func @brgemm_int8_loop_carried_zero_acc(
    %arg0: memref<16x64x64x4xi8>, %arg1: memref<16x64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC) {
  %cst = arith.constant dense<0> : !vecC
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC

      %r:2 = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc0 = %cst, %acc1 = %cst) -> (!vecC, !vecC) {
        %2:2 = scf.for %arg5 = %c0 to %c16 step %c1 iter_args(%arg6 = %acc0, %arg7 = %acc1) -> (!vecC, !vecC) {
          %3:2 = scf.for %arg8 = %c0 to %c64 step %c16 iter_args(%arg9 = %arg6, %arg10 = %arg7) -> (!vecC, !vecC) {

            %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg8, 0] [1, 16, 16, 4] [1, 1, 1, 1] :
                    memref<16x64x64x4xi8> to !memrefA
            %subview_1 = memref.subview %arg1[%arg5, %arg8, %arg4, 0] [1, 16, 32, 4] [1, 1, 1, 1] :
                    memref<16x64x128x4xi8> to !memrefB
            %5 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 :
                    !memrefA, !vecAB
            %6 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1 :
                    !memrefB, !vecAB
            %7 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1 :
                    !memrefB, !vecAB

            %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                    ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                    %5, %6, %arg9 {unroll_shape = array<i64: 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
            %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                    ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                    %5, %7, %arg10 {unroll_shape = array<i64: 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

            scf.yield %8, %9 : !vecC, !vecC
          }
          scf.yield %3#0, %3#1 : !vecC, !vecC
        }

        %10 = arith.addi %2#0, %bias : !vecC
        %11 = arith.addi %2#1, %bias : !vecC
        scf.yield %10, %11 : !vecC, !vecC
      }

      vector.transfer_write %r#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %r#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @brgemm_int8_loop_carried_zero_acc
// CHECK: scf.for {{.*}} iter_args(%[[ACC0:arg[0-9]+]] = %{{.+}}, %[[ACC1:arg[0-9]+]] = %{{.+}})
// CHECK-COUNT-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-2: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: x86.amx.tile_store %[[BUF:.+]][%{{.+}}, %{{.+}}], %{{.+}}#0
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %{{.+}}#1
// CHECK: %[[RES0:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.+]] = vector.transfer_read %[[BUF]]
// CHECK: arith.addi %[[RES0]], %[[ACC0]] : vector<16x16xi32>
// CHECK: arith.addi %[[RES1]], %[[ACC1]] : vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Only one of the reduction loop accumulators is carried in by an enclosing
// loop, the other one starts from zero.
// Only the carried value is added to its AMX result.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_carried_and_zero_acc(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC) {
  %cst = arith.constant dense<0> : !vecC
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC

      %r = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc0 = %cst) -> (!vecC) {
        %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %acc0, %arg7 = %cst) -> (!vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                  memref<64x64x4xi8> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                  memref<64x128x4xi8> to !memrefB
          %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                  !memrefA, !vecAB
          %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                  !memrefB, !vecAB
          %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                  !memrefB, !vecAB

          %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          scf.yield %8, %9 : !vecC, !vecC
        }

        vector.transfer_write %4#1, %subview[%c0, %c16] :
                  !vecC, !memrefC
        %10 = arith.addi %4#0, %bias : !vecC
        scf.yield %10 : !vecC
      }

      vector.transfer_write %r, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_int8_loop_carried_and_zero_acc
// CHECK: scf.for {{.*}} iter_args(%[[ACC0:arg[0-9]+]] = %{{.+}})
// CHECK-COUNT-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: %[[TILES:.+]]:2 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: x86.amx.tile_store %[[BUF:.+]][%{{.+}}, %{{.+}}], %[[TILES]]#0
// CHECK: x86.amx.tile_store %[[BUF]][%{{.+}}, %{{.+}}], %[[TILES]]#1
// CHECK: %[[RES0:.+]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.+]] = vector.transfer_read %[[BUF]]
// CHECK: arith.addi %[[RES0]], %[[ACC0]] : vector<16x16xi32>
// CHECK-NOT: arith.addi %[[RES1]]
// CHECK: vector.transfer_write %[[RES1]]
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// One of the reduction loop accumulators is carried in by an enclosing loop,
// the other one is read from memory: not supported.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @negative_matmul_int8_loop_carried_and_memory_acc(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %r = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc0 = %2) -> (!vecC) {
        %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %acc0, %arg7 = %3) -> (!vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                  memref<64x64x4xi8> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                  memref<64x128x4xi8> to !memrefB
          %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                  !memrefA, !vecAB
          %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                  !memrefB, !vecAB
          %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                  !memrefB, !vecAB

          %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          scf.yield %8, %9 : !vecC, !vecC
        }

        vector.transfer_write %4#1, %subview[%c0, %c16] :
                  !vecC, !memrefC
        %10 = arith.addi %4#0, %bias : !vecC
        scf.yield %10 : !vecC
      }

      vector.transfer_write %r, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @negative_matmul_int8_loop_carried_and_memory_acc
// CHECK-NOT: x86.amx
// CHECK-COUNT-2: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The accumulator of a contraction is computed inside the reduction loop
// instead of entering it through the loop init args: not supported.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @negative_matmul_int8_loop_acc_in_loop(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>,
    %bias: !vecC) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %r:2 = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc0 = %2, %acc1 = %3) -> (!vecC, !vecC) {
        %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %acc0, %arg7 = %acc1) -> (!vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                  memref<64x64x4xi8> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                  memref<64x128x4xi8> to !memrefB
          %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                  !memrefA, !vecAB
          %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                  !memrefB, !vecAB
          %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                  !memrefB, !vecAB
          %acc = arith.addi %arg7, %bias : !vecC

          %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                  ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                  %5, %7, %acc {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          scf.yield %8, %9 : !vecC, !vecC
        }

        %10 = arith.addi %4#0, %bias : !vecC
        %11 = arith.addi %4#1, %bias : !vecC
        scf.yield %10, %11 : !vecC, !vecC
      }

      vector.transfer_write %r#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %r#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @negative_matmul_int8_loop_acc_in_loop
// CHECK-NOT: x86.amx
// CHECK-COUNT-2: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The reduction loop accumulators are carried in by an enclosing loop, with
// the operands packed during the computation.
// The carried values are added to the AMX results instead of reloading C.

!vecA = vector<16x32xbf16>
!vecB = vector<32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<32x32xbf16, strided<[96, 1], offset: ?>>
!memrefB = memref<32x32xbf16, strided<[128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>

func.func @online_packing_bf16_loop_carried_acc(%arg0: memref<64x96xbf16>, %arg1: memref<96x128xbf16>, %arg2: memref<64x128xf32>, %bias: !vecC) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c96 = arith.constant 96 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 :
                !memrefC, !vecC

      %r:4 = scf.for %iv = %c0 to %c2 step %c1 iter_args(%acc0 = %2, %acc1 = %3, %acc2 = %4, %acc3 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c96 step %c32 iter_args(%arg11 = %acc0, %arg12 = %acc1, %arg13 = %acc2, %arg14 = %acc3) -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg3, %arg10] [32, 32] [1, 1] :
                memref<64x96xbf16> to !memrefA
          %subview_1 = memref.subview %arg1[%arg10, %arg4] [32, 32] [1, 1] :
                memref<96x128xbf16> to !memrefB
          %8 = vector.transfer_read %subview_0[%c0, %c0], %1 :
                !memrefA, !vecA
          %9 = vector.transfer_read %subview_0[%c16, %c0], %1 :
                !memrefA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0], %1 :
                !memrefB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c16], %1 :
                !memrefB, !vecB

          %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %10, %arg11 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %11, %arg12 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %10, %arg13 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %11, %arg14 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC

          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        %a = arith.addf %7#0, %bias : !vecC
        %b = arith.addf %7#1, %bias : !vecC
        %c = arith.addf %7#2, %bias : !vecC
        %d = arith.addf %7#3, %bias : !vecC
        scf.yield %a, %b, %c, %d : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %r#3, %subview[%c16, %c16] :
                !vecC, !memrefC
      vector.transfer_write %r#2, %subview[%c16, %c0] :
                !vecC, !memrefC
      vector.transfer_write %r#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %r#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }
  return
}

// CHECK-LABEL: @online_packing_bf16_loop_carried_acc
// CHECK: scf.for {{.*}} iter_args(%[[ACC0:arg[0-9]+]] = %{{.+}}, %[[ACC1:arg[0-9]+]] = %{{.+}}, %[[ACC2:arg[0-9]+]] = %{{.+}}, %[[ACC3:arg[0-9]+]] = %{{.+}})
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: x86.amx.tile_mulf
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NOT: arith.addf {{.*}} : vector<16xf32>
// CHECK: %[[RES0:.+]] = vector.transfer_read
// CHECK: %[[RES1:.+]] = vector.transfer_read
// CHECK: %[[RES2:.+]] = vector.transfer_read
// CHECK: %[[RES3:.+]] = vector.transfer_read
// CHECK: arith.addf %[[RES0]], %[[ACC0]] : vector<16x16xf32>
// CHECK: arith.addf %[[RES1]], %[[ACC1]] : vector<16x16xf32>
// CHECK: arith.addf %[[RES2]], %[[ACC2]] : vector<16x16xf32>
// CHECK: arith.addf %[[RES3]], %[[ACC3]] : vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x32xbf16>
!vecB = vector<1x32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x32xbf16, strided<[6144, 96, 1], offset: ?>>
!memrefB = memref<1x32x32xbf16, strided<[12288, 128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @online_packing_bf16_loop_acc_after_vc(%arg0: memref<16x64x96xbf16>, %arg1: memref<16x96x128xbf16>, %arg2: memref<64x128xf32>) -> memref<64x128xf32> {
  %cst = arith.constant dense<0.000000e+00> : vector<16x16xf32>
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c96 = arith.constant 96 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %6:4 = scf.for %arg5 = %c0 to %c16 step %c1 iter_args(%arg6 = %cst, %arg7 = %cst, %arg8 = %cst, %arg9 = %cst) -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c96 step %c32 iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9) -> (!vecC, !vecC, !vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10] [1, 32, 32] [1, 1, 1] :
                memref<16x64x96xbf16> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4] [1, 32, 32] [1, 1, 1] :
                memref<16x96x128xbf16> to !memrefB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1 :
                !memrefA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1 :
                !memrefB, !vecB

          %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %10, %arg11 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %11, %arg12 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %10, %arg13 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %11, %arg14 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC

          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }

      %cst_1 = arith.constant dense<4.000000e+00> : vector<16x16xf32>
      %d = arith.addf %6#3, %cst_1 : vector<16x16xf32>
      %c = arith.addf %6#2, %cst_1 : vector<16x16xf32>
      %b = arith.addf %6#1, %cst_1 : vector<16x16xf32>
      %a = arith.addf %6#0, %cst_1 : vector<16x16xf32>

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      vector.transfer_write %d, %subview[%c16, %c16] :
                !vecC, !memrefC
      vector.transfer_write %c, %subview[%c16, %c0] :
                !vecC, !memrefC
      vector.transfer_write %b, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %a, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xf32>
  memref.copy %arg2, %alloc : memref<64x128xf32> to memref<64x128xf32>
  return %alloc : memref<64x128xf32>
}

// CHECK-LABEL: @online_packing_bf16_loop_acc_after_vc
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.transfer_read {{.*}} vector<32xbf16>
// CHECK: vector.transfer_read {{.*}} vector<32xbf16>
// CHECK: vector.shuffle{{.*}}[0, 32, 1, 33, 2, 34, 3, 35, 8, 40, 9, 41, 10, 42, 11, 43, 16, 48, 17, 49, 18, 50, 19, 51, 24, 56, 25, 57, 26, 58, 27, 59] : vector<32xbf16>, vector<32xbf16>
// CHECK-NEXT: vector.shuffle{{.*}}[4, 36, 5, 37, 6, 38, 7, 39, 12, 44, 13, 45, 14, 46, 15, 47, 20, 52, 21, 53, 22, 54, 23, 55, 28, 60, 29, 61, 30, 62, 31, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: x86.amx.tile_load
// CHECK: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<16x16x4xf8E4M3FN>
!vecC = vector<16x16xf32>
!memrefA = memref<16x16x4xf8E4M3FN, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xf8E4M3FN, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_f8E4M3FN_loop(%arg0: memref<64x64x4xf8E4M3FN>, %arg1: memref<64x128x4xf8E4M3FN>, %arg2: memref<64x128xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : f8E4M3FN
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xf8E4M3FN> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xf8E4M3FN> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @matmul_f8E4M3FN_loop
// CHECK-2: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK-3: x86.amx.tile_load
// CHECK-2: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<1x16x16x4xi8>
!vecC = vector<1x16x16xi32>
!memrefA = memref<1x16x16x4xi8, strided<[16384, 256, 4, 1], offset: ?>>
!memrefB = memref<1x16x32x4xi8, strided<[32768, 512, 4, 1], offset: ?>>
!memrefC = memref<1x16x32xi32, strided<[8192, 128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d3)>

func.func @batch_matmul_int8_loop(%arg0: memref<16x64x64x4xi8>, %arg1: memref<16x64x128x4xi8>, %arg2: memref<16x64x128xi32>) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c16 step %c1 {

        %subview = memref.subview %arg2[%arg5, %arg3, %arg4] [1, 16, 32] [1, 1, 1] :
                memref<16x64x128xi32> to !memrefC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0 :
                !memrefC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0 :
                !memrefC, !vecC
        %4:2 = scf.for %arg6 = %c0 to %c64 step %c16 iter_args(%arg7 = %2, %arg8 = %3) -> (!vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg6, 0] [1, 16, 16, 4] [1, 1, 1, 1] :
                memref<16x64x64x4xi8> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4, 0] [1, 16, 32, 4] [1, 1, 1, 1] :
                memref<16x64x128x4xi8> to !memrefB
          %5 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 :
                !memrefA, !vecAB
          %6 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1 :
                !memrefB, !vecAB
          %7 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1 :
                !memrefB, !vecAB
          %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg7 {unroll_shape = array<i64: 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg8 {unroll_shape = array<i64: 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          scf.yield %8, %9 : !vecC, !vecC
        }

        vector.transfer_write %4#1, %subview[%c0, %c0, %c16] :
                !vecC, !memrefC
        vector.transfer_write %4#0, %subview[%c0, %c0, %c0] :
                !vecC, !memrefC
      }
    }
  }
  return
}

// CHECK-LABEL: @batch_matmul_int8_loop
// CHECK-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-3: x86.amx.tile_load
// CHECK-2: x86.amx.tile_muli
// CHECK: scf.yield {{.*}} !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xi32>, vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x32xbf16>
!vecB = vector<1x32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x32xbf16, strided<[6144, 96, 1], offset: ?>>
!memrefB = memref<1x32x32xbf16, strided<[12288, 128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @online_packing_bf16_loop(%arg0: memref<16x64x96xbf16>, %arg1: memref<16x96x128xbf16>, %arg2: memref<64x128xf32>) -> memref<64x128xf32> {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c96 = arith.constant 96 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 :
                !memrefC, !vecC

      %6:4 = scf.for %arg5 = %c0 to %c16 step %c1 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c96 step %c32 iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9) -> (!vecC, !vecC, !vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10] [1, 32, 32] [1, 1, 1] :
                memref<16x64x96xbf16> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4] [1, 32, 32] [1, 1, 1] :
                memref<16x96x128xbf16> to !memrefB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1 :
                !memrefA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1 :
                !memrefB, !vecB

          %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %10, %arg11 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %11, %arg12 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %10, %arg13 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %11, %arg14 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC

          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16] :
                !vecC, !memrefC
      vector.transfer_write %6#2, %subview[%c16, %c0] :
                !vecC, !memrefC
      vector.transfer_write %6#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %6#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xf32>
  memref.copy %arg2, %alloc : memref<64x128xf32> to memref<64x128xf32>
  return %alloc : memref<64x128xf32>
}

// CHECK-LABEL: @online_packing_bf16_loop
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.transfer_read {{.*}} vector<32xbf16>
// CHECK: vector.transfer_read {{.*}} vector<32xbf16>
// CHECK: vector.shuffle{{.*}}[0, 32, 1, 33, 2, 34, 3, 35, 8, 40, 9, 41, 10, 42, 11, 43, 16, 48, 17, 49, 18, 50, 19, 51, 24, 56, 25, 57, 26, 58, 27, 59] : vector<32xbf16>, vector<32xbf16>
// CHECK-NEXT: vector.shuffle{{.*}}[4, 36, 5, 37, 6, 38, 7, 39, 12, 44, 13, 45, 14, 46, 15, 47, 20, 52, 21, 53, 22, 54, 23, 55, 28, 60, 29, 61, 30, 62, 31, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: x86.amx.tile_load
// CHECK: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x32xbf16>
!vecB = vector<32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<32x32xbf16, strided<[96, 1], offset: ?>>
!memrefB = memref<32x32xbf16, strided<[128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>

func.func @online_packing_bf16_loop_lb_non_zero(%arg0: memref<64x96xbf16>, %arg1: memref<96x128xbf16>, %arg2: memref<64x128xf32>, %klb: index, %kub: index) -> memref<64x128xf32> {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c96 = arith.constant 96 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 :
                !memrefC, !vecC

      %7:4 = scf.for %arg10 = %klb to %kub step %c32 iter_args(%arg11 = %2, %arg12 = %3, %arg13 = %4, %arg14 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg3, %arg10] [32, 32] [1, 1] :
              memref<64x96xbf16> to !memrefA
        %subview_1 = memref.subview %arg1[%arg10, %arg4] [32, 32] [1, 1] :
              memref<96x128xbf16> to !memrefB
        %8 = vector.transfer_read %subview_0[%c0, %c0], %1 :
              !memrefA, !vecA
        %9 = vector.transfer_read %subview_0[%c16, %c0], %1 :
              !memrefA, !vecA
        %10 = vector.transfer_read %subview_1[%c0, %c0], %1 :
              !memrefB, !vecB
        %11 = vector.transfer_read %subview_1[%c0, %c16], %1 :
              !memrefB, !vecB

        %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %8, %10, %arg11 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
        %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %8, %11, %arg12 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
        %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %9, %10, %arg13 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
        %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %9, %11, %arg14 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC

        scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %7#3, %subview[%c16, %c16] :
                !vecC, !memrefC
      vector.transfer_write %7#2, %subview[%c16, %c0] :
                !vecC, !memrefC
      vector.transfer_write %7#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %7#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xf32>
  memref.copy %arg2, %alloc : memref<64x128xf32> to memref<64x128xf32>
  return %alloc : memref<64x128xf32>
}

// CHECK-LABEL: @online_packing_bf16_loop_lb_non_zero
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.shuffle{{.*}}[0, 32, 1, 33, 2, 34, 3, 35, 8, 40, 9, 41, 10, 42, 11, 43, 16, 48, 17, 49, 18, 50, 19, 51, 24, 56, 25, 57, 26, 58, 27, 59] : vector<32xbf16>, vector<32xbf16>
// CHECK-NEXT: vector.shuffle{{.*}}[4, 36, 5, 37, 6, 38, 7, 39, 12, 44, 13, 45, 14, 46, 15, 47, 20, 52, 21, 53, 22, 54, 23, 55, 28, 60, 29, 61, 30, 62, 31, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: x86.amx.tile_load
// CHECK: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The accumulator buffer is added up row-wise as a whole, so it must hold
// exactly the 16x32 register block.

!vecA = vector<16x32xbf16>
!vecB = vector<32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<16x32xbf16, strided<[96, 1], offset: ?>>
!memrefB = memref<32x32xbf16, strided<[128, 1], offset: ?>>

#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>

func.func @negative_online_packing_bf16_loop_wide_acc_buffer(%arg0: memref<16x96xbf16>, %arg1: memref<96x128xbf16>, %arg2: memref<16x64xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c96 = arith.constant 96 : index
  %2 = vector.transfer_read %arg2[%c0, %c0], %0 {in_bounds = [true, true]} : memref<16x64xf32>, !vecC
  %3 = vector.transfer_read %arg2[%c0, %c16], %0 {in_bounds = [true, true]} : memref<16x64xf32>, !vecC
  %4:2 = scf.for %arg3 = %c0 to %c96 step %c32 iter_args(%arg4 = %2, %arg5 = %3) -> (!vecC, !vecC) {
    %subview_0 = memref.subview %arg0[%c0, %arg3] [16, 32] [1, 1] :
          memref<16x96xbf16> to !memrefA
    %subview_1 = memref.subview %arg1[%arg3, %c0] [32, 32] [1, 1] :
          memref<96x128xbf16> to !memrefB
    %5 = vector.transfer_read %subview_0[%c0, %c0], %1 {in_bounds = [true, true]} : !memrefA, !vecA
    %6 = vector.transfer_read %subview_1[%c0, %c0], %1 {in_bounds = [true, true]} : !memrefB, !vecB
    %7 = vector.transfer_read %subview_1[%c0, %c16], %1 {in_bounds = [true, true]} : !memrefB, !vecB
    %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
          ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
          %5, %6, %arg4 : !vecA, !vecB into !vecC
    %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
          ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
          %5, %7, %arg5 : !vecA, !vecB into !vecC
    scf.yield %8, %9 : !vecC, !vecC
  }
  vector.transfer_write %4#1, %arg2[%c0, %c16] {in_bounds = [true, true]} : !vecC, memref<16x64xf32>
  vector.transfer_write %4#0, %arg2[%c0, %c0] {in_bounds = [true, true]} : !vecC, memref<16x64xf32>
  return
}

// CHECK-LABEL: @negative_online_packing_bf16_loop_wide_acc_buffer
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}


// -----

!vecA = vector<16x64xf8E5M2>
!vecB = vector<64x16xf8E5M2>
!vecC = vector<16x16xf32>
!memrefA = memref<32x64xf8E5M2, strided<[256, 1], offset: ?>>
!memrefB = memref<64x32xf8E5M2, strided<[128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
func.func @online_packing_f8E5M2_matmul_loop(%arg0: memref<64x256xf8E5M2>, %arg1: memref<256x128xf8E5M2>, %arg2: memref<64x128xf32>) -> memref<64x128xf32> {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : f8E5M2
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] : memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 : !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 : !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 : !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 : !memrefC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c256 step %c64 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg3, %arg5] [32, 64] [1, 1] : memref<64x256xf8E5M2> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4] [64, 32] [1, 1] : memref<256x128xf8E5M2> to !memrefB
        %7 = vector.transfer_read %subview_0[%c0, %c0], %1 : !memrefA, !vecA
        %8 = vector.transfer_read %subview_0[%c16, %c0], %1 : !memrefA, !vecA
        %9 = vector.transfer_read %subview_1[%c0, %c0], %1 : !memrefB, !vecB
        %10 = vector.transfer_read %subview_1[%c0, %c16], %1 : !memrefB, !vecB
        %11 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %7, %9, %arg6 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %7, %10, %arg7 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %9, %arg8 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %10, %arg9 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16] : !vecC, !memrefC
      vector.transfer_write %6#2, %subview[%c16, %c0] : !vecC, !memrefC
      vector.transfer_write %6#1, %subview[%c0, %c16] : !vecC, !memrefC
      vector.transfer_write %6#0, %subview[%c0, %c0] : !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xf32>
  memref.copy %arg2, %alloc : memref<64x128xf32> to memref<64x128xf32>
  return %alloc : memref<64x128xf32>
}

// CHECK-LABEL: @online_packing_f8E5M2_matmul_loop
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.transfer_read {{.*}} vector<2x32xf8E5M2>
// CHECK-NEXT: vector.shape_cast {{.*}} : vector<2x32xf8E5M2> to vector<64xf8E5M2>
// CHECK: vector.transfer_read {{.*}} vector<2x32xf8E5M2>
// CHECK-NEXT: vector.shape_cast {{.*}} : vector<2x32xf8E5M2> to vector<64xf8E5M2>
// CHECK: vector.shuffle{{.*}}[0, 32, 64, 96, 1, 33, 65, 97, 2, 34, 66, 98, 3, 35, 67, 99, 8, 40, 72, 104, 9, 41, 73, 105, 10, 42, 74, 106, 11, 43, 75, 107, 16, 48, 80, 112, 17, 49, 81, 113, 18, 50, 82, 114, 19, 51, 83, 115, 24, 56, 88, 120, 25, 57, 89, 121, 26, 58, 90, 122, 27, 59, 91, 123] : vector<64xf8E5M2>, vector<64xf8E5M2>
// CHECK-NEXT: vector.shuffle{{.*}}[4, 36, 68, 100, 5, 37, 69, 101, 6, 38, 70, 102, 7, 39, 71, 103, 12, 44, 76, 108, 13, 45, 77, 109, 14, 46, 78, 110, 15, 47, 79, 111, 20, 52, 84, 116, 21, 53, 85, 117, 22, 54, 86, 118, 23, 55, 87, 119, 28, 60, 92, 124, 29, 61, 93, 125, 30, 62, 94, 126, 31, 63, 95, 127] : vector<64xf8E5M2>, vector<64xf8E5M2>
// CHECK: x86.amx.tile_load
// CHECK: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<1x16x16x2xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x2xbf16, strided<[1024, 32, 2, 1], offset: ?>>
!memrefB = memref<1x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d2, d3)>

func.func @brgemm_bf16_with_cano(%arg0: memref<16x32x16x2xbf16>, %arg1: memref<16x16x32x2xbf16>, %arg2: memref<32x32xf32>) -> memref<32x32xf32> {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c1 = arith.constant 1 : index
  %2 = vector.transfer_read %arg2[%c0, %c0], %0 : memref<32x32xf32>, !vecC
  %3 = vector.transfer_read %arg2[%c0, %c16], %0 : memref<32x32xf32>, !vecC
  %4 = vector.transfer_read %arg2[%c16, %c0], %0 : memref<32x32xf32>, !vecC
  %5 = vector.transfer_read %arg2[%c16, %c16], %0 : memref<32x32xf32>, !vecC

  %6:4 = scf.for %arg3 = %c0 to %c16 step %c1 iter_args(%arg4 = %2, %arg5 = %3, %arg6 = %4, %arg7 = %5) -> (!vecC, !vecC, !vecC, !vecC) {

    %subview = memref.subview %arg0[%arg3, 0, 0, 0] [1, 32, 16, 2] [1, 1, 1, 1] : memref<16x32x16x2xbf16> to !memrefA
    %subview_0 = memref.subview %arg1[%arg3, 0, 0, 0] [1, 16, 32, 2] [1, 1, 1, 1] : memref<16x16x32x2xbf16> to !memrefB

    %7 = vector.transfer_read %subview[%c0, %c0, %c0, %c0], %1 : !memrefA, !vecAB
    %8 = vector.transfer_read %subview[%c0, %c16, %c0, %c0], %1 : !memrefA, !vecAB
    %9 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 : !memrefB, !vecAB
    %10 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1 : !memrefB, !vecAB

    %11 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
        ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
        %7, %9, %arg4 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
    %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
        ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
        %7, %10, %arg5 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
    %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
        ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
        %8, %9, %arg6 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
    %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
        ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
        %8, %10, %arg7 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
    scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
  }

  vector.transfer_write %6#3, %arg2[%c16, %c16] : !vecC, memref<32x32xf32>
  vector.transfer_write %6#2, %arg2[%c16, %c0] : !vecC, memref<32x32xf32>
  vector.transfer_write %6#1, %arg2[%c0, %c16] : !vecC, memref<32x32xf32>
  vector.transfer_write %6#0, %arg2[%c0, %c0] : !vecC, memref<32x32xf32>
  %alloc = memref.alloc() : memref<32x32xf32>
  memref.copy %arg2, %alloc : memref<32x32xf32> to memref<32x32xf32>
  return %alloc : memref<32x32xf32>
}

// CHECK-LABEL: @brgemm_bf16_with_cano
// CHECK-1: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-4: x86.amx.tile_load
// CHECK-4: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x64xi8>
!vecB = vector<64x16xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x64xi8, strided<[256, 1], offset: ?>>
!memrefB = memref<64x32xi8, strided<[128, 1], offset: ?>>
!memrefC = memref<32x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
func.func @online_packing_int8_matmul_loop(%arg0: memref<64x256xi8>, %arg1: memref<256x128xi8>, %arg2: memref<64x128xi32>) -> memref<64x128xi32> {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c32 = arith.constant 32 : index
  %bias = arith.constant dense<13> : !vecC
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] : memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 : !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 : !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 : !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 : !memrefC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c256 step %c64 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg3, %arg5] [32, 64] [1, 1] : memref<64x256xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4] [64, 32] [1, 1] : memref<256x128xi8> to !memrefB
        %7 = vector.transfer_read %subview_0[%c0, %c0], %1 : !memrefA, !vecA
        %8 = vector.transfer_read %subview_0[%c16, %c0], %1 : !memrefA, !vecA
        %9 = vector.transfer_read %subview_1[%c0, %c0], %1 : !memrefB, !vecB
        %10 = vector.transfer_read %subview_1[%c0, %c16], %1 : !memrefB, !vecB
        %11 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %7, %9, %arg6 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %7, %10, %arg7 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %9, %arg8 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %10, %arg9 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
      }

      %7 = arith.addi %6#3, %bias : !vecC
      %8 = arith.addi %6#2, %bias : !vecC
      %9 = arith.addi %6#1, %bias : !vecC
      %10 = arith.addi %6#0, %bias : !vecC

      vector.transfer_write %7, %subview[%c16, %c16] : !vecC, !memrefC
      vector.transfer_write %8, %subview[%c16, %c0] : !vecC, !memrefC
      vector.transfer_write %9, %subview[%c0, %c16] : !vecC, !memrefC
      vector.transfer_write %10, %subview[%c0, %c0] : !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xi32>
  memref.copy %arg2, %alloc : memref<64x128xi32> to memref<64x128xi32>
  return %alloc : memref<64x128xi32>
}

// CHECK-LABEL: @online_packing_int8_matmul_loop
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: vector.transfer_read {{.*}} vector<2x32xi8>
// CHECK-NEXT: vector.shape_cast {{.*}} : vector<2x32xi8> to vector<64xi8>  
// CHECK: vector.transfer_read {{.*}} vector<2x32xi8>
// CHECK-NEXT: vector.shape_cast {{.*}} : vector<2x32xi8> to vector<64xi8>
// CHECK: vector.shuffle{{.*}}[0, 32, 64, 96, 1, 33, 65, 97, 2, 34, 66, 98, 3, 35, 67, 99, 8, 40, 72, 104, 9, 41, 73, 105, 10, 42, 74, 106, 11, 43, 75, 107, 16, 48, 80, 112, 17, 49, 81, 113, 18, 50, 82, 114, 19, 51, 83, 115, 24, 56, 88, 120, 25, 57, 89, 121, 26, 58, 90, 122, 27, 59, 91, 123] : vector<64xi8>, vector<64xi8>
// CHECK-NEXT: vector.shuffle{{.*}}[4, 36, 68, 100, 5, 37, 69, 101, 6, 38, 70, 102, 7, 39, 71, 103, 12, 44, 76, 108, 13, 45, 77, 109, 14, 46, 78, 110, 15, 47, 79, 111, 20, 52, 84, 116, 21, 53, 85, 117, 22, 54, 86, 118, 23, 55, 87, 119, 28, 60, 92, 124, 29, 61, 93, 125, 30, 62, 94, 126, 31, 63, 95, 127] : vector<64xi8>, vector<64xi8>
// CHECK: x86.amx.tile_load
// CHECK: x86.amx.tile_muli
// CHECK: scf.yield {{.*}} !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xi32>, vector<16xi32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xi32>, vector<16xi32>
// CHECK-COUNT-4: arith.addi
// CHECK-NOT: scf.for {{.*}} vector<16x16xi32>, vector<16x16xi32>, vector<16x16xi32>, vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x4xi8>
!vecB = vector<1x16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<1x32x16x4xi8>
!memrefB = memref<1x16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_invalid_vc_kind(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<mul>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_invalid_vc_kind
// CHECK-NOT: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK-NOT: x86.amx.tile_muli
// CHECK-NOT: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x32x16x2xbf16>
!vecB = vector<1x16x32x2xbf16>
!vecC = vector<1x32x32xf32>
!memrefA = memref<1x32x16x2xbf16>
!memrefB = memref<1x16x32x2xbf16>
!memrefC = memref<1x32x32xf32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d2)>
func.func @negative_wrong_dimensions(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["parallel", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_wrong_dimensions
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_mulf
// CHECK-NOT: x86.amx.tile_store 
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefB = memref<16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_no_memref_source_LHS(
  %arg0: !vecA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %arg0, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_no_memref_source_LHS
// CHECK-NOT: x86.amx.tile_load {{.*}} !x86.amx.tile<16x64xi8>
// CHECK-NOT: x86.amx.tile_muli
// CHECK-NOT: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xi32>
// CHECK: vector.contract


module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x32xbf16>
!vecB = vector<1x32x32xbf16>
!vecC = vector<16x32xf32>
!memrefA = memref<1x32x32xbf16>
!memrefB = memref<1x32x32xbf16>
!memrefC = memref<32x32xf32>
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @negative_wrong_dimensions_online_packing(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_wrong_dimensions_online_packing
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: vector.shuffle
// CHECK-NOT: x86.amx.tile_mulf
// CHECK-NOT: x86.amx.tile_store
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @negative_VCs_LHS_src_differ(%arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>, %arg13: memref<64x64x4xi8>) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_negative = memref.subview %arg13[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %odd_load = vector.transfer_read %subview_negative[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %odd_load, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @negative_VCs_LHS_src_differ
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-NOT: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_muli
// CHECK-NOT: scf.yield {{.*}} !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK: scf.for {{.*}} -> (vector<16x16xi32>, vector<16x16xi32>) {
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x4xi8>
!vecB = vector<1x16x32x4xi8>
!vecC = vector<1x16x32xi32>
!memrefA = memref<1x16x16x4xi8, strided<[16384, 256, 4, 1], offset: ?>>
!memrefB = memref<1x16x32x4xi8, strided<[32768, 512, 4, 1], offset: ?>>
!memrefC = memref<1x16x32xi32, strided<[8192, 128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d3)>

func.func @negative_wrong_N_dim(%arg0: memref<16x64x64x4xi8>, %arg1: memref<16x64x128x4xi8>, %arg2: memref<16x64x128xi32>) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c16 step %c1 {

        %subview = memref.subview %arg2[%arg5, %arg3, %arg4] [1, 16, 32] [1, 1, 1] :
                memref<16x64x128xi32> to !memrefC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0 :
                !memrefC, !vecC
        %3 = scf.for %arg6 = %c0 to %c64 step %c16 iter_args(%arg7 = %2) -> (!vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg6, 0] [1, 16, 16, 4] [1, 1, 1, 1] :
                memref<16x64x64x4xi8> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4, 0] [1, 16, 32, 4] [1, 1, 1, 1] :
                memref<16x64x128x4xi8> to !memrefB
          %4 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 :
                !memrefA, !vecA
          %5 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1 :
                !memrefB, !vecB
          %6 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %4, %5, %arg7 {unroll_shape = array<i64: 1, 4, 16, 32, 16>} : !vecA, !vecB into !vecC
          scf.yield %6 : !vecC
        }
        vector.transfer_write %3, %subview[%c0, %c0, %c0] :
                !vecC, !memrefC
      }
    }
  }
  return
}

// CHECK-LABEL: @negative_wrong_N_dim
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_muli
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x32xbf16>
!vecB = vector<32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<32x32xbf16, strided<[96, 1], offset: ?>>
!memrefB = memref<32x32xbf16, strided<[128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>

func.func @negative_online_packing_bf16_dynamic_loop_step(%arg0: memref<64x96xbf16>, %arg1: memref<96x128xbf16>, %arg2: memref<64x128xf32>, %kStep: index) -> memref<64x128xf32> {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c96 = arith.constant 96 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 :
                !memrefC, !vecC

      %7:4 = scf.for %arg10 = %c0 to %c32 step %kStep iter_args(%arg11 = %2, %arg12 = %3, %arg13 = %4, %arg14 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg3, %arg10] [32, 32] [1, 1] :
              memref<64x96xbf16> to !memrefA
        %subview_1 = memref.subview %arg1[%arg10, %arg4] [32, 32] [1, 1] :
              memref<96x128xbf16> to !memrefB
        %8 = vector.transfer_read %subview_0[%c0, %c0], %1 :
              !memrefA, !vecA
        %9 = vector.transfer_read %subview_0[%c16, %c0], %1 :
              !memrefA, !vecA
        %10 = vector.transfer_read %subview_1[%c0, %c0], %1 :
              !memrefB, !vecB
        %11 = vector.transfer_read %subview_1[%c0, %c16], %1 :
              !memrefB, !vecB

        %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %8, %10, %arg11 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
        %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %8, %11, %arg12 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
        %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %9, %10, %arg13 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
        %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %9, %11, %arg14 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC

        scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %7#3, %subview[%c16, %c16] :
                !vecC, !memrefC
      vector.transfer_write %7#2, %subview[%c16, %c0] :
                !vecC, !memrefC
      vector.transfer_write %7#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %7#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xf32>
  memref.copy %arg2, %alloc : memref<64x128xf32> to memref<64x128xf32>
  return %alloc : memref<64x128xf32>
}

// CHECK-LABEL: @negative_online_packing_bf16_dynamic_loop_step
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_mulf
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<1x1x16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<1x1x16x16x4xi8, strided<[262144, 16384, 256, 4, 1], offset: ?>>
!memrefB = memref<1x1x16x32x4xi8, strided<[524288, 32768, 512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d5, d2)>
#map1 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d5, d4, d2)>
#map2 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d3, d4)>

func.func @negative_reduction_loop_depth_3(%arg0: memref<2x16x64x64x4xi8>, %arg1: memref<2x16x64x128x4xi8>, %arg2: memref<64x128xi32>) attributes {dlti.target_system_spec = #dlti.target_system_spec<"CPU" = #dlti.target_device_spec<"reg_gemm_unroll" = [16, 16, 16]>>} {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c2 step %c1 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {
        %5:2 = scf.for %arg8 = %c0 to %c16 step %c1 iter_args(%arg9 = %arg6, %arg10 = %arg7) -> (!vecC, !vecC) {
          %6:2 = scf.for %arg11 = %c0 to %c64 step %c16 iter_args(%arg12 = %arg9, %arg13 = %arg10) -> (!vecC, !vecC) {
            %subview_0 = memref.subview %arg0[%arg5, %arg8, %arg3, %arg11, 0] [1, 1, 16, 16, 4] [1, 1, 1, 1, 1] :
                memref<2x16x64x64x4xi8> to !memrefA
            %subview_1 = memref.subview %arg1[%arg5, %arg8, %arg11, %arg4, 0] [1, 1, 16, 32, 4] [1, 1, 1, 1, 1] :
                memref<2x16x64x128x4xi8> to !memrefB
            %7 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0, %c0], %1 :
                !memrefA, !vecAB
            %8 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0, %c0], %1 :
                !memrefB, !vecAB
            %9 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c16, %c0], %1 :
                !memrefB, !vecAB

            %10 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %7, %8, %arg12 {unroll_shape = array<i64: 1, 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
            %11 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %7, %9, %arg13 {unroll_shape = array<i64: 1, 1, 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
            scf.yield %10, %11 : !vecC, !vecC
          }
          scf.yield %6#0, %6#1 : !vecC, !vecC
        }
        scf.yield %5#0, %5#1 : !vecC, !vecC
      }

      vector.transfer_write %4#1, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }
  return
}


// CHECK-LABEL: @negative_reduction_loop_depth_3
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_muli
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x2xf16>
!vecB = vector<1x16x16x2xf16>
!vecC = vector<16x16xf16>
!memrefA = memref<1x32x16x2xf16>
!memrefB = memref<1x16x32x2xf16>
!memrefC = memref<32x32xf16>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_wrong_acc_type_f16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : f16
  %32 = ub.poison : f16

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_wrong_acc_type_f16
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_mulf
// CHECK-NOT: x86.amx.tile_store
// CHECK: vector.contract


module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x2xbf16>
!vecB = vector<1x16x16x2xbf16>
!vecC = vector<16x16xbf16>
!memrefA = memref<1x32x16x2xbf16>
!memrefB = memref<1x16x32x2xbf16>
!memrefC = memref<32x32xbf16>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_wrong_acc_type_bf16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : bf16
  %32 = ub.poison : bf16

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_wrong_acc_type_bf16
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_mulf
// CHECK-NOT: x86.amx.tile_store
// CHECK: vector.contract


module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x64xi8>
!vecB = vector<64x16xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x64xi8, strided<[256, 1], offset: ?>>
!memrefB = memref<64x32xi8, strided<[128, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>

func.func @negative_vc_wrong_order_no_pair(%arg0: memref<64x256xi8>, %arg1: memref<256x128xi8>, %arg2: memref<64x128xi32>) -> memref<64x128xi32> {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1]
                : memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
                : !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
                : !memrefC, !vecC
      %4:2 = scf.for %arg5 = %c0 to %c256 step %c64 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg3, %arg5] [16, 64] [1, 1]
                : memref<64x256xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4] [64, 32] [1, 1]
                : memref<256x128xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0], %1
                : !memrefA, !vecA
        %6 = vector.transfer_read %subview_1[%c0, %c0], %1
                : !memrefB, !vecB
        %7 = vector.transfer_read %subview_1[%c0, %c16], %1
                : !memrefB, !vecB
        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        scf.yield %9, %8 : !vecC, !vecC
      }
      vector.transfer_write %4#1, %subview[%c0, %c16]
                : !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0]
                : !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xi32>
  memref.copy %arg2, %alloc : memref<64x128xi32> to memref<64x128xi32>
  return %alloc : memref<64x128xi32>
}


// CHECK-LABEL: @negative_vc_wrong_order_no_pair
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_muli
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x64xi8>
!vecB = vector<64x16xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x64xi8, strided<[256, 1], offset: ?>>
!memrefB = memref<64x16xi8, strided<[128, 1], offset: ?>>
!memrefC = memref<32x16xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>

func.func @negative_vc_no_pair(%arg0: memref<64x256xi8>, %arg1: memref<256x128xi8>, %arg2: memref<64x128xi32>) -> memref<64x128xi32> {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %c32 = arith.constant 32 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c16 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 16] [1, 1] : memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
                : !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c16, %c0], %0
                : !memrefC, !vecC
      %4:2 = scf.for %arg5 = %c0 to %c256 step %c64 iter_args(%arg6 = %2, %arg7 = %3) -> (!vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg3, %arg5] [32, 64] [1, 1]
                : memref<64x256xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4] [64, 16] [1, 1]
                : memref<256x128xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0], %1
                : !memrefA, !vecA
        %6 = vector.transfer_read %subview_0[%c16, %c0], %1
                : !memrefA, !vecA
        %7 = vector.transfer_read %subview_1[%c0, %c0], %1
                : !memrefB, !vecB
        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg6 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %6, %7, %arg7 {unroll_shape = array<i64: 16, 16, 64>} : !vecA, !vecB into !vecC
        scf.yield %8, %9 : !vecC, !vecC
      }
      vector.transfer_write %4#1, %subview[%c16, %c0]
                : !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0]
                : !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xi32>
  memref.copy %arg2, %alloc : memref<64x128xi32> to memref<64x128xi32>
  return %alloc : memref<64x128xi32>
}

// CHECK-LABEL: @negative_vc_no_pair
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_muli
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The LHS is read straight from a function argument, so there is no subview
// to re-create for other iterations: the loop body is cloned instead.

!vecA = vector<1x16x32xbf16>
!vecB = vector<1x32x16xbf16>
!vecC = vector<16x16xf32>
!memrefB = memref<1x32x32xbf16, strided<[4096, 128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[32, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @online_packing_bf16_loop_lhs_from_arg(%arg0: memref<16x64x32xbf16>, %arg1: memref<16x32x128xbf16>, %arg2: memref<64x32xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    %acc = memref.subview %arg2[%arg3, 0] [32, 32] [1, 1] : memref<64x32xf32> to !memrefC
    %2 = vector.transfer_read %acc[%c0, %c0], %0 {in_bounds = [true, true]} : !memrefC, !vecC
    %3 = vector.transfer_read %acc[%c0, %c16], %0 {in_bounds = [true, true]} : !memrefC, !vecC
    %4 = arith.addi %arg3, %c16 : index
    %5 = vector.transfer_read %acc[%c16, %c0], %0 {in_bounds = [true, true]} : !memrefC, !vecC
    %6 = vector.transfer_read %acc[%c16, %c16], %0 {in_bounds = [true, true]} : !memrefC, !vecC
    %7:4 = scf.for %arg4 = %c0 to %c16 step %c1 iter_args(%arg5 = %2, %arg6 = %3, %arg7 = %5, %arg8 = %6) -> (!vecC, !vecC, !vecC, !vecC) {
      %rhs = memref.subview %arg1[%arg4, 0, 0] [1, 32, 32] [1, 1, 1]
        : memref<16x32x128xbf16> to !memrefB
      %8 = vector.transfer_read %arg0[%arg4, %arg3, %c0], %1 {in_bounds = [true, true, true]}
        : memref<16x64x32xbf16>, !vecA
      %9 = vector.transfer_read %arg0[%arg4, %4, %c0], %1 {in_bounds = [true, true, true]}
        : memref<16x64x32xbf16>, !vecA
      %10 = vector.transfer_read %rhs[%c0, %c0, %c0], %1 {in_bounds = [true, true, true]}
        : !memrefB, !vecB
      %11 = vector.transfer_read %rhs[%c0, %c0, %c16], %1 {in_bounds = [true, true, true]}
        : !memrefB, !vecB
      %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %8, %10, %arg5 : !vecA, !vecB into !vecC
      %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %8, %11, %arg6 : !vecA, !vecB into !vecC
      %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %9, %10, %arg7 : !vecA, !vecB into !vecC
      %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
              ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %9, %11, %arg8 : !vecA, !vecB into !vecC
      scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
    }
    vector.transfer_write %7#3, %acc[%c16, %c16] {in_bounds = [true, true]} : !vecC, !memrefC
    vector.transfer_write %7#2, %acc[%c16, %c0] {in_bounds = [true, true]} : !vecC, !memrefC
    vector.transfer_write %7#1, %acc[%c0, %c16] {in_bounds = [true, true]} : !vecC, !memrefC
    vector.transfer_write %7#0, %acc[%c0, %c0] {in_bounds = [true, true]} : !vecC, !memrefC
  }
  return
}

// CHECK-LABEL: @online_packing_bf16_loop_lhs_from_arg(
// CHECK-SAME: %[[A:[^:]+]]: memref<16x64x32xbf16>
// CHECK: scf.for %[[M:.+]] = %{{.+}} to
// CHECK: %[[M16:.+]] = arith.addi %[[M]], %{{.+}} : index
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: scf.for %[[B:.+]] = %{{.+}} to {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.shuffle
// CHECK: x86.amx.tile_load %[[A]][%[[B]], %[[M]], %{{.+}}]
// CHECK-COUNT-2: x86.amx.tile_mulf
// CHECK: x86.amx.tile_load %[[A]][%[[B]], %[[M16]], %{{.+}}]
// CHECK-COUNT-2: x86.amx.tile_mulf
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %0 {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x16x4xi8>
!memrefB = memref<16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>

func.func @negative_no_acc_op(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC, %arg3: !vecC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB
  
  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %arg3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC
  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_no_acc_op
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %0 {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!tensorA = tensor<32x16x4xi8>
!memrefB = memref<16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_lhs_tensor(
  %arg0: !tensorA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !tensorA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB
  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC
  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_lhs_tensor
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x16x4xi8>
!tensorB = tensor<16x32x4xi8>
!memrefC = memref<32x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_rhs_tensor(
  %arg0: !memrefA, %arg1: !tensorB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !tensorB, !vecB
  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !memrefC
  return %arg2 : !memrefC
}

// CHECK-LABEL: @negative_rhs_tensor
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<16x16x4xi8>
!vecB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<32x16x4xi8>
!memrefB = memref<16x32x4xi8>
!tensorC = tensor<32x32xi32>
#map = affine_map<(d4, d1, d2, d3) -> (d1, d3, d4)>
#map1 = affine_map<(d4, d1, d2, d3) -> (d3, d2, d4)>
#map2 = affine_map<(d4, d1, d2, d3) -> (d1, d2)>
func.func @negative_acc_tensor(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !tensorC) -> !tensorC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : i8
  %32 = ub.poison : i32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 :
        !memrefB, !vecB
  %3 = vector.transfer_read %arg2[%c0, %c0], %32 : !tensorC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  %5 = vector.transfer_write %4, %arg2[%c0, %c0] : !vecC, !tensorC
  return %5 : !tensorC
}

// CHECK-LABEL: @negative_acc_tensor
// CHECK-NOT: x86.amx
// CHECK: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>
!memrefC = memref<16x32xi32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @negative_mixed_acc(%arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>, %arg2: memref<64x128xi32>) {
  %cst_1 = arith.constant dense<0> : vector<16x16xi32>
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %arg3 = %c0 to %c64 step %c16 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [16, 32] [1, 1] :
                memref<64x128xi32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 :
                !memrefC, !vecC

      %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %2, %arg7 = %cst_1) -> (!vecC, !vecC) {

        %subview_0 = memref.subview %arg0[%arg3, %arg5, 0] [16, 16, 4] [1, 1, 1] :
                memref<64x64x4xi8> to !memrefA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [16, 32, 4] [1, 1, 1] :
                memref<64x128x4xi8> to !memrefB
        %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
                !memrefA, !vecAB
        %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
                !memrefB, !vecAB
        %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
                !memrefB, !vecAB

        %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
        %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

        scf.yield %8, %9 : !vecC, !vecC
      }
      %add = arith.addi %4#1, %3 : vector<16x16xi32>
      vector.transfer_write %add, %subview[%c0, %c16] :
                !vecC, !memrefC
      vector.transfer_write %4#0, %subview[%c0, %c0] :
                !vecC, !memrefC
    }
  }

  return
}

// CHECK-LABEL: @negative_mixed_acc
// CHECK-NOT: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-NOT: scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-NOT: x86.amx.tile_load
// CHECK-NOT: x86.amx.tile_muli
// CHECK-NOT: scf.yield {{.*}} !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>


module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Contractions with masked or out-of-bounds reads are not lowered, as tile
// loads read every element.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefAB = memref<32x32x4xi8>
!memrefC = memref<32x32xi32>
!bufAB = memref<64x64x4xi8>
!subAB = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!subC = memref<16x32xi32>
#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @negative_matmul_int8_masked_lhs(
  %arg0: !memrefAB, %arg1: !memrefAB, %arg2: !memrefC, %mask: vector<16x16x4xi1>)
{
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %lhs = vector.transfer_read %arg0[%c0, %c0, %c0], %pad, %mask : !memrefAB, !vecAB
  %rhs = vector.transfer_read %arg1[%c0, %c0, %c0], %pad : !memrefAB, !vecAB
  %acc = vector.transfer_read %arg2[%c0, %c0], %pad32 : !memrefC, !vecC
  %res = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : !vecAB, !vecAB into !vecC
  vector.transfer_write %res, %arg2[%c0, %c0] : !vecC, !memrefC
  return
}

// CHECK-LABEL: @negative_matmul_int8_masked_lhs(
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_matmul_int8_out_of_bounds_rhs(
  %arg0: !memrefAB, %arg1: !memrefAB, %arg2: !memrefC, %i: index)
{
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %lhs = vector.transfer_read %arg0[%c0, %c0, %c0], %pad : !memrefAB, !vecAB
  %rhs = vector.transfer_read %arg1[%i, %c0, %c0], %pad : !memrefAB, !vecAB
  %acc = vector.transfer_read %arg2[%c0, %c0], %pad32 : !memrefC, !vecC
  %res = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : !vecAB, !vecAB into !vecC
  vector.transfer_write %res, %arg2[%c0, %c0] : !vecC, !memrefC
  return
}

// CHECK-LABEL: @negative_matmul_int8_out_of_bounds_rhs(
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_matmul_int8_masked_acc(
  %arg0: !memrefAB, %arg1: !memrefAB, %arg2: !memrefC, %mask: vector<16x16xi1>)
{
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %lhs = vector.transfer_read %arg0[%c0, %c0, %c0], %pad : !memrefAB, !vecAB
  %rhs = vector.transfer_read %arg1[%c0, %c0, %c0], %pad : !memrefAB, !vecAB
  %acc = vector.transfer_read %arg2[%c0, %c0], %pad32, %mask : !memrefC, !vecC
  %res = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : !vecAB, !vecAB into !vecC
  vector.transfer_write %res, %arg2[%c0, %c0] : !vecC, !memrefC
  return
}

// CHECK-LABEL: @negative_matmul_int8_masked_acc(
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_matmul_int8_loop_out_of_bounds_lhs(
  %arg0: !bufAB, %arg1: !bufAB, %arg2: !subC, %i: index)
{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %acc = vector.transfer_read %arg2[%c0, %c0], %pad32 : !subC, !vecC
  %loop = scf.for %k = %c0 to %c64 step %c16 iter_args(%iter = %acc) -> !vecC {
    %subA = memref.subview %arg0[0, %k, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %subB = memref.subview %arg1[%k, 0, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %lhs = vector.transfer_read %subA[%i, %c0, %c0], %pad : !subAB, !vecAB
    %rhs = vector.transfer_read %subB[%c0, %c0, %c0], %pad : !subAB, !vecAB
    %res = vector.contract {
      indexing_maps = [#map, #map1, #map2],
      iterator_types = ["reduction", "parallel", "parallel", "reduction"],
      kind = #vector.kind<add>}
      %lhs, %rhs, %iter : !vecAB, !vecAB into !vecC
    scf.yield %res : !vecC
  }
  vector.transfer_write %loop, %arg2[%c0, %c0] : !vecC, !subC
  return
}

// CHECK-LABEL: @negative_matmul_int8_loop_out_of_bounds_lhs(
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_matmul_int8_loop_masked_rhs(
  %arg0: !bufAB, %arg1: !bufAB, %arg2: !subC, %mask: vector<16x16x4xi1>)
{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %acc = vector.transfer_read %arg2[%c0, %c0], %pad32 : !subC, !vecC
  %loop = scf.for %k = %c0 to %c64 step %c16 iter_args(%iter = %acc) -> !vecC {
    %subA = memref.subview %arg0[0, %k, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %subB = memref.subview %arg1[%k, 0, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %lhs = vector.transfer_read %subA[%c0, %c0, %c0], %pad : !subAB, !vecAB
    %rhs = vector.transfer_read %subB[%c0, %c0, %c0], %pad, %mask : !subAB, !vecAB
    %res = vector.contract {
      indexing_maps = [#map, #map1, #map2],
      iterator_types = ["reduction", "parallel", "parallel", "reduction"],
      kind = #vector.kind<add>}
      %lhs, %rhs, %iter : !vecAB, !vecAB into !vecC
    scf.yield %res : !vecC
  }
  vector.transfer_write %loop, %arg2[%c0, %c0] : !vecC, !subC
  return
}

// CHECK-LABEL: @negative_matmul_int8_loop_masked_rhs(
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_matmul_int8_loop_masked_acc(
  %arg0: !bufAB, %arg1: !bufAB, %arg2: !subC, %mask: vector<16x16xi1>)
{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %acc0 = vector.transfer_read %arg2[%c0, %c0], %pad32 : !subC, !vecC
  %acc1 = vector.transfer_read %arg2[%c0, %c16], %pad32, %mask : !subC, !vecC
  %loop:2 = scf.for %k = %c0 to %c64 step %c16 iter_args(%iter0 = %acc0, %iter1 = %acc1) -> (!vecC, !vecC) {
    %subA = memref.subview %arg0[0, %k, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %subB = memref.subview %arg1[%k, 0, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %lhs = vector.transfer_read %subA[%c0, %c0, %c0], %pad : !subAB, !vecAB
    %rhs = vector.transfer_read %subB[%c0, %c0, %c0], %pad : !subAB, !vecAB
    %res0 = vector.contract {
      indexing_maps = [#map, #map1, #map2],
      iterator_types = ["reduction", "parallel", "parallel", "reduction"],
      kind = #vector.kind<add>}
      %lhs, %rhs, %iter0 : !vecAB, !vecAB into !vecC
    %res1 = vector.contract {
      indexing_maps = [#map, #map1, #map2],
      iterator_types = ["reduction", "parallel", "parallel", "reduction"],
      kind = #vector.kind<add>}
      %lhs, %rhs, %iter1 : !vecAB, !vecAB into !vecC
    scf.yield %res0, %res1 : !vecC, !vecC
  }
  vector.transfer_write %loop#0, %arg2[%c0, %c0] : !vecC, !subC
  vector.transfer_write %loop#1, %arg2[%c0, %c16] : !vecC, !subC
  return
}

// CHECK-LABEL: @negative_matmul_int8_loop_masked_acc(
// CHECK-NOT: x86.amx
// CHECK-COUNT-2: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The zero initialized accumulation results are not written to memory.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefA = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!memrefB = memref<16x32x4xi8, strided<[512, 4, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_loop_result_not_written(
    %arg0: memref<64x64x4xi8>, %arg1: memref<64x128x4xi8>) -> (!vecC, !vecC) {
  %cst = arith.constant dense<0> : !vecC
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c16 = arith.constant 16 : index

  %4:2 = scf.for %arg5 = %c0 to %c64 step %c16 iter_args(%arg6 = %cst, %arg7 = %cst) -> (!vecC, !vecC) {

    %subview_0 = memref.subview %arg0[0, %arg5, 0] [16, 16, 4] [1, 1, 1] :
            memref<64x64x4xi8> to !memrefA
    %subview_1 = memref.subview %arg1[%arg5, 0, 0] [16, 32, 4] [1, 1, 1] :
            memref<64x128x4xi8> to !memrefB
    %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 :
            !memrefA, !vecAB
    %6 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 :
            !memrefB, !vecAB
    %7 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1 :
            !memrefB, !vecAB

    %8 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
            ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %5, %6, %arg6 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC
    %9 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
            ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %5, %7, %arg7 {unroll_shape = array<i64: 4, 16, 16, 16>} : !vecAB, !vecAB into !vecC

    scf.yield %8, %9 : !vecC, !vecC
  }

  return %4#0, %4#1 : !vecC, !vecC
}

// CHECK-LABEL: @matmul_int8_loop_result_not_written
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK-COUNT-2: x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK: %[[TILES:.+]]:2 = scf.for {{.*}} -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK-COUNT-2: x86.amx.tile_muli
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>
// CHECK: %[[BUF:.+]] = memref.alloca() : memref<32x16xi32>
// CHECK-NEXT: x86.amx.tile_store %[[BUF]][%[[C0]], %[[C0]]], %[[TILES]]#0
// CHECK-NEXT: x86.amx.tile_store %[[BUF]][%[[C16]], %[[C0]]], %[[TILES]]#1
// CHECK-NEXT: %[[RES0:.+]] = vector.transfer_read %[[BUF]][%[[C0]], %[[C0]]]
// CHECK-NEXT: %[[RES1:.+]] = vector.transfer_read %[[BUF]][%[[C16]], %[[C0]]]
// CHECK-NEXT: return %[[RES0]], %[[RES1]] : vector<16x16xi32>, vector<16x16xi32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x16x2xf16>
!vecB = vector<1x16x16x2xf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x2xf16>
!memrefB = memref<1x16x32x2xf16>
!memrefC = memref<32x32xf32>
#map = affine_map<(d0, d4, d1, d2, d3) -> (d0, d1, d3, d4)>
#map1 = affine_map<(d0, d4, d1, d2, d3) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d4, d1, d2, d3) -> (d1, d2)>
func.func @brgemm_f16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : f16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0, %c0], %0 {in_bounds = [true, true, true, true]} :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0, %c0], %0 {in_bounds = [true, true, true, true]} :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 {in_bounds = [true, true]} : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] {in_bounds = [true, true]} : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @brgemm_f16
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x32xf16>
!vecB = vector<1x32x16xf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x32xf16>
!memrefB = memref<1x32x32xf16>
!memrefC = memref<32x32xf32>
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @online_packing_f16(
  %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) -> !memrefC
{
  %c0 = arith.constant 0 : index
  %0 = ub.poison : f16
  %32 = ub.poison : f32

  %1 = vector.transfer_read %arg0[%c0, %c0, %c0], %0 {in_bounds = [true, true, true]} :
        !memrefA, !vecA
  %2 = vector.transfer_read %arg1[%c0, %c0, %c0], %0 {in_bounds = [true, true, true]} :
        !memrefB, !vecB

  %3 = vector.transfer_read %arg2[%c0, %c0], %32 {in_bounds = [true, true]} : !memrefC, !vecC

  %4 = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %1, %2, %3 : !vecA, !vecB into !vecC

  vector.transfer_write %4, %arg2[%c0, %c0] {in_bounds = [true, true]} : !vecC, !memrefC

  return %arg2 : !memrefC
}

// CHECK-LABEL: @online_packing_f16
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xf16>
// CHECK: scf.for
// CHECK: vector.shuffle{{.*}}[0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23] : vector<16xf16>, vector<16xf16>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31] : vector<16xf16>, vector<16xf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x32xf16>
// CHECK: x86.amx.tile_load {{.*}} !x86.amx.tile<16x16xf32>
// CHECK: x86.amx.tile_mulf
// CHECK: x86.amx.tile_store {{.*}} !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecAB = vector<1x16x16x2xf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x16x2xf16, strided<[8192, 128, 2, 1], offset: ?>>
!memrefB = memref<1x16x32x2xf16, strided<[16384, 256, 2, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d4, d3, d1)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d2, d3)>

func.func @brgemm_f16_loop(%arg0: memref<16x64x64x2xf16>, %arg1: memref<16x64x128x2xf16>, %arg2: memref<64x128xf32>) -> memref<64x128xf32>  {
  %0 = ub.poison : f32
  %1 = ub.poison : f16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index

  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC

      %6:4 = scf.for %arg5 = %c0 to %c16 step %c1 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c16 iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9) -> (!vecC, !vecC, !vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10, 0] [1, 32, 16, 2] [1, 1, 1, 1] :
                memref<16x64x64x2xf16> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0] [1, 16, 32, 2] [1, 1, 1, 1] :
                memref<16x64x128x2xf16> to !memrefB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefA, !vecAB
          %9 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefB, !vecAB

          %10 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %9, %arg11 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefB, !vecAB
          %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %11, %arg12 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %13 = vector.transfer_read %subview_0[%c0, %c16, %c0, %c0], %1 {in_bounds = [true, true, true, true]} :
                !memrefA, !vecAB
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %13, %9, %arg13 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC
          %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %13, %11, %arg14 {unroll_shape = array<i64: 1, 2, 16, 16, 16>} : !vecAB, !vecAB into !vecC

          scf.yield %10, %12, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }

      vector.transfer_write %6#3, %subview[%c16, %c16] {in_bounds = [true, true]} :
        !vecC, !memrefC
      vector.transfer_write %6#2, %subview[%c16, %c0] {in_bounds = [true, true]} :
        !vecC, !memrefC
      vector.transfer_write %6#1, %subview[%c0, %c16] {in_bounds = [true, true]} :
        !vecC, !memrefC
      vector.transfer_write %6#0, %subview[%c0, %c0] {in_bounds = [true, true]} :
        !vecC, !memrefC
    }
  }

  return %arg2 : memref<64x128xf32>
}

// CHECK-LABEL: @brgemm_f16_loop
// CHECK-COUNT-2: scf.for
// CHECK-COUNT-4: x86.amx.tile_load {{.*}} : memref<32x32xf32, strided<[128, 1], offset: ?>> into !x86.amx.tile<16x16xf32>
// CHECK-COUNT-2: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK-DAG: x86.amx.tile_load
// CHECK-DAG: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: x86.amx.tile_zero
// CHECK-COUNT-4: x86.amx.tile_store {{.*}} : memref<32x32xf32, strided<[128, 1], offset: ?>>, !x86.amx.tile<16x16xf32>
// CHECK-NOT: vector.transfer_write
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!vecA = vector<1x16x32xf16>
!vecB = vector<1x32x16xf16>
!vecC = vector<16x16xf32>
!memrefA = memref<1x32x32xf16, strided<[6144, 96, 1], offset: ?>>
!memrefB = memref<1x32x32xf16, strided<[12288, 128, 1], offset: ?>>
!memrefC = memref<32x32xf32, strided<[128, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @online_packing_f16_loop(%arg0: memref<16x64x96xf16>, %arg1: memref<16x96x128xf16>, %arg2: memref<64x128xf32>) -> memref<64x128xf32> {
  %0 = ub.poison : f32
  %1 = ub.poison : f16
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c16 = arith.constant 16 : index
  %c96 = arith.constant 96 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c64 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {

      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1] :
                memref<64x128xf32> to !memrefC
      %2 = vector.transfer_read %subview[%c0, %c0], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0 {in_bounds = [true, true]} :
                !memrefC, !vecC

      %6:4 = scf.for %arg5 = %c0 to %c16 step %c1 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c96 step %c32 iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9) -> (!vecC, !vecC, !vecC, !vecC) {

          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10] [1, 32, 32] [1, 1, 1] :
                memref<16x64x96xf16> to !memrefA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4] [1, 32, 32] [1, 1, 1] :
                memref<16x96x128xf16> to !memrefB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1 {in_bounds = [true, true, true]} :
                !memrefA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1 {in_bounds = [true, true, true]} :
                !memrefA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1 {in_bounds = [true, true, true]} :
                !memrefB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1 {in_bounds = [true, true, true]} :
                !memrefB, !vecB

          %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %10, %arg11 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %8, %11, %arg12 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %10, %arg13 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC
          %15 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
                ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
                %9, %11, %arg14 {unroll_shape = array<i64: 1, 16, 16, 32>} : !vecA, !vecB into !vecC

          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16] {in_bounds = [true, true]} :
                !vecC, !memrefC
      vector.transfer_write %6#2, %subview[%c16, %c0] {in_bounds = [true, true]} :
                !vecC, !memrefC
      vector.transfer_write %6#1, %subview[%c0, %c16] {in_bounds = [true, true]} :
                !vecC, !memrefC
      vector.transfer_write %6#0, %subview[%c0, %c0] {in_bounds = [true, true]} :
                !vecC, !memrefC
    }
  }
  %alloc = memref.alloc() : memref<64x128xf32>
  memref.copy %arg2, %alloc : memref<64x128xf32> to memref<64x128xf32>
  return %alloc : memref<64x128xf32>
}

// CHECK-LABEL: @online_packing_f16_loop
// CHECK-COUNT-4: x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4: scf.for {{.*}} -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.transfer_read {{.*}} vector<32xf16>
// CHECK: vector.transfer_read {{.*}} vector<32xf16>
// CHECK: vector.shuffle{{.*}}[0, 32, 1, 33, 2, 34, 3, 35, 8, 40, 9, 41, 10, 42, 11, 43, 16, 48, 17, 49, 18, 50, 19, 51, 24, 56, 25, 57, 26, 58, 27, 59] : vector<32xf16>, vector<32xf16>
// CHECK-NEXT: vector.shuffle{{.*}}[4, 36, 5, 37, 6, 38, 7, 39, 12, 44, 13, 45, 14, 46, 15, 47, 20, 52, 21, 53, 22, 54, 23, 55, 28, 60, 29, 61, 30, 62, 31, 63] : vector<32xf16>, vector<32xf16>
// CHECK: x86.amx.tile_load
// CHECK: x86.amx.tile_mulf
// CHECK: scf.yield {{.*}} : !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>
// CHECK: vector.shuffle{{.*}}[0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// CHECK-NEXT: vector.shuffle{{.*}}[8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// CHECK-NOT: scf.for {{.*}} vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Tile stores write every element, so masked accumulator writes are kept and
// read the result back from a temporary buffer.

!vecAB = vector<16x16x4xi8>
!vecC = vector<16x16xi32>
!memrefAB = memref<32x32x4xi8>
!memrefC = memref<32x32xi32>
!bufAB = memref<64x64x4xi8>
!subAB = memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
!subC = memref<16x32xi32>
#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

func.func @matmul_int8_masked_write(
  %arg0: !memrefAB, %arg1: !memrefAB, %arg2: !memrefC, %mask: vector<16x16xi1>)
{
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %lhs = vector.transfer_read %arg0[%c0, %c0, %c0], %pad : !memrefAB, !vecAB
  %rhs = vector.transfer_read %arg1[%c0, %c0, %c0], %pad : !memrefAB, !vecAB
  %acc = vector.transfer_read %arg2[%c0, %c0], %pad32 : !memrefC, !vecC
  %res = vector.contract {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["reduction", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : !vecAB, !vecAB into !vecC
  vector.mask %mask { vector.transfer_write %res, %arg2[%c0, %c0] : !vecC, !memrefC } : vector<16x16xi1>
  return
}

// CHECK-LABEL: @matmul_int8_masked_write(
// CHECK-SAME: %[[MASK:[^:]*]]: vector<16x16xi1>
// CHECK: x86.amx.tile_muli
// CHECK: %[[BUF:.*]] = memref.alloca()
// CHECK: x86.amx.tile_store %[[BUF]]
// CHECK: %[[RES:.*]] = vector.transfer_read %[[BUF]]
// CHECK: vector.mask %[[MASK]] { vector.transfer_write %[[RES]], %arg2

func.func @matmul_int8_loop_masked_write(
  %arg0: !bufAB, %arg1: !bufAB, %arg2: !subC, %mask: vector<16x16xi1>)
{
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0 : i8
  %pad32 = arith.constant 0 : i32
  %acc0 = vector.transfer_read %arg2[%c0, %c0], %pad32 : !subC, !vecC
  %acc1 = vector.transfer_read %arg2[%c0, %c16], %pad32 : !subC, !vecC
  %loop:2 = scf.for %k = %c0 to %c64 step %c16 iter_args(%iter0 = %acc0, %iter1 = %acc1) -> (!vecC, !vecC) {
    %subA = memref.subview %arg0[0, %k, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %subB = memref.subview %arg1[%k, 0, 0] [16, 16, 4] [1, 1, 1] : !bufAB to !subAB
    %lhs = vector.transfer_read %subA[%c0, %c0, %c0], %pad : !subAB, !vecAB
    %rhs = vector.transfer_read %subB[%c0, %c0, %c0], %pad : !subAB, !vecAB
    %res0 = vector.contract {
      indexing_maps = [#map, #map1, #map2],
      iterator_types = ["reduction", "parallel", "parallel", "reduction"],
      kind = #vector.kind<add>}
      %lhs, %rhs, %iter0 : !vecAB, !vecAB into !vecC
    %res1 = vector.contract {
      indexing_maps = [#map, #map1, #map2],
      iterator_types = ["reduction", "parallel", "parallel", "reduction"],
      kind = #vector.kind<add>}
      %lhs, %rhs, %iter1 : !vecAB, !vecAB into !vecC
    scf.yield %res0, %res1 : !vecC, !vecC
  }
  vector.transfer_write %loop#0, %arg2[%c0, %c0] : !vecC, !subC
  vector.mask %mask { vector.transfer_write %loop#1, %arg2[%c0, %c16] : !vecC, !subC } : vector<16x16xi1>
  return
}

// CHECK-LABEL: @matmul_int8_loop_masked_write(
// CHECK-SAME: %[[MASK:[^:]*]]: vector<16x16xi1>
// CHECK-COUNT-2: x86.amx.tile_muli
// CHECK: %[[BUF:.*]] = memref.alloca()
// CHECK-COUNT-2: x86.amx.tile_store %[[BUF]]
// CHECK: %[[RES0:.*]] = vector.transfer_read %[[BUF]]
// CHECK: %[[RES1:.*]] = vector.transfer_read %[[BUF]]
// CHECK: vector.transfer_write %[[RES0]], %arg2
// CHECK: vector.mask %[[MASK]] { vector.transfer_write %[[RES1]], %arg2

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The reduction loop carries another value besides the accumulator. Rewriting
// would have to keep the original loop alive and compute the reduction twice.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @negative_matmul_int8_loop_extra_iter_arg(%lhs: memref<16x64x4xi8>, %rhs: memref<64x16x4xi8>, %out: memref<16x16xi32>) -> index {
  %zero = arith.constant dense<0> : vector<16x16xi32>
  %pad = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %r:2 = scf.for %k = %c0 to %c64 step %c16 iter_args(%acc = %zero, %cnt = %c0) -> (vector<16x16xi32>, index) {
    %lhs_tile = memref.subview %lhs[0, %k, 0] [16, 16, 4] [1, 1, 1] : memref<16x64x4xi8> to memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
    %rhs_tile = memref.subview %rhs[%k, 0, 0] [16, 16, 4] [1, 1, 1] : memref<64x16x4xi8> to memref<16x16x4xi8, strided<[64, 4, 1], offset: ?>>
    %a = vector.transfer_read %lhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %b = vector.transfer_read %rhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[64, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %d = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b, %acc : vector<16x16x4xi8>, vector<16x16x4xi8> into vector<16x16xi32>
    %next = arith.addi %cnt, %c1 : index
    scf.yield %d, %next : vector<16x16xi32>, index
  }
  vector.transfer_write %r#0, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x16xi32>
  return %r#1 : index
}

// CHECK-LABEL: @negative_matmul_int8_loop_extra_iter_arg
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The VNNI RHS is filled by an operand producer in the reduction loop, so the
// loop body is cloned without software pipelining. The tiles are loaded where
// the operands are read, after the producer, and the accumulators are loaded
// and stored in place.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @vnni_int8_operand_producer(%lhs: memref<16x64x4xi8>, %rhs: memref<64x32x4xi8>, %out: memref<16x32xi32>) {
  %pad = ub.poison : i8
  %pad32 = ub.poison : i32
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %buf = memref.alloca() : memref<16x32x4xi8>
  %acc0 = vector.transfer_read %out[%c0, %c0], %pad32 {in_bounds = [true, true]} : memref<16x32xi32>, vector<16x16xi32>
  %acc1 = vector.transfer_read %out[%c0, %c16], %pad32 {in_bounds = [true, true]} : memref<16x32xi32>, vector<16x16xi32>
  %r:2 = scf.for %k = %c0 to %c64 step %c16 iter_args(%a0 = %acc0, %a1 = %acc1) -> (vector<16x16xi32>, vector<16x16xi32>) {
    %src = memref.subview %rhs[%k, 0, 0] [16, 32, 4] [1, 1, 1] : memref<64x32x4xi8> to memref<16x32x4xi8, strided<[128, 4, 1], offset: ?>>
    memref.copy %src, %buf : memref<16x32x4xi8, strided<[128, 4, 1], offset: ?>> to memref<16x32x4xi8>
    %lhs_tile = memref.subview %lhs[0, %k, 0] [16, 16, 4] [1, 1, 1] : memref<16x64x4xi8> to memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
    %a = vector.transfer_read %lhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %b0 = vector.transfer_read %buf[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x32x4xi8>, vector<16x16x4xi8>
    %b1 = vector.transfer_read %buf[%c0, %c16, %c0], %pad {in_bounds = [true, true, true]} : memref<16x32x4xi8>, vector<16x16x4xi8>
    %d0 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %a, %b0, %a0 : vector<16x16x4xi8>, vector<16x16x4xi8> into vector<16x16xi32>
    %d1 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
            %a, %b1, %a1 : vector<16x16x4xi8>, vector<16x16x4xi8> into vector<16x16xi32>
    scf.yield %d0, %d1 : vector<16x16xi32>, vector<16x16xi32>
  }
  vector.transfer_write %r#0, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x32xi32>
  vector.transfer_write %r#1, %out[%c0, %c16] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x32xi32>
  return
}

// CHECK-LABEL: @vnni_int8_operand_producer(
// CHECK-SAME: %[[LHS:[^:]+]]: memref<16x64x4xi8>, %[[RHS:[^:]+]]: memref<64x32x4xi8>, %[[OUT:[^:]+]]: memref<16x32xi32>
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG: %[[C64:.+]] = arith.constant 64 : index
// CHECK: %[[BUF:.+]] = memref.alloca() : memref<16x32x4xi8>
// CHECK: %[[ACC0:.+]] = x86.amx.tile_load %[[OUT]][%[[C0]], %[[C0]]] : memref<16x32xi32> into !x86.amx.tile<16x16xi32>
// CHECK: %[[ACC1:.+]] = x86.amx.tile_load %[[OUT]][%[[C0]], %[[C16]]] : memref<16x32xi32> into !x86.amx.tile<16x16xi32>
// CHECK: %[[RES:.+]]:2 = scf.for {{.*}} iter_args(%[[A0:.+]] = %[[ACC0]], %[[A1:.+]] = %[[ACC1]]) -> (!x86.amx.tile<16x16xi32>, !x86.amx.tile<16x16xi32>) {
// CHECK: memref.copy {{.*}}, %[[BUF]]
// CHECK: %[[BUF2D:.+]] = memref.collapse_shape %[[BUF]] {{\[}}[0], [1, 2]] : memref<16x32x4xi8> into memref<16x128xi8>
// CHECK: %[[A:.+]] = x86.amx.tile_load {{.*}} : memref<16x64xi8, strided<[256, 1], offset: ?>> into !x86.amx.tile<16x64xi8>
// CHECK: %[[B0:.+]] = x86.amx.tile_load %[[BUF2D]][%[[C0]], %[[C0]]] : memref<16x128xi8> into !x86.amx.tile<16x64xi8>
// CHECK: %[[D0:.+]] = x86.amx.tile_muli %[[A]], %[[B0]], %[[A0]]
// CHECK: %[[B1:.+]] = x86.amx.tile_load %[[BUF2D]][%[[C0]], %[[C64]]] : memref<16x128xi8> into !x86.amx.tile<16x64xi8>
// CHECK: %[[D1:.+]] = x86.amx.tile_muli %[[A]], %[[B1]], %[[A1]]
// CHECK: scf.yield %[[D0]], %[[D1]]
// CHECK: x86.amx.tile_store %[[OUT]][%[[C0]], %[[C0]]], %[[RES]]#0
// CHECK: x86.amx.tile_store %[[OUT]][%[[C0]], %[[C16]]], %[[RES]]#1
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Flat bf16 operands filled by operand producers in a batch-reduce loop nest.
// The pair of RHS tiles is packed into VNNI layout in every iteration, after
// the cloned producers.

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @online_packing_bf16_operand_producers(%lhs: memref<4x16x64xf32>, %rhs: memref<4x64x32xbf16>, %out: memref<16x32xbf16>) {
  %pad = ub.poison : bf16
  %padf = ub.poison : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant dense<0.0> : vector<16x16xf32>
  %bufA = memref.alloca() : memref<1x16x32xbf16>
  %bufB = memref.alloca() : memref<1x32x32xbf16>
  %r:2 = scf.for %b = %c0 to %c4 step %c1 iter_args(%o0 = %zero, %o1 = %zero) -> (vector<16x16xf32>, vector<16x16xf32>) {
    %s:2 = scf.for %k = %c0 to %c64 step %c32 iter_args(%a0 = %o0, %a1 = %o1) -> (vector<16x16xf32>, vector<16x16xf32>) {
      %af = vector.transfer_read %lhs[%b, %c0, %k], %padf {in_bounds = [true, true]} : memref<4x16x64xf32>, vector<16x32xf32>
      %at = arith.truncf %af : vector<16x32xf32> to vector<16x32xbf16>
      vector.transfer_write %at, %bufA[%c0, %c0, %c0] {in_bounds = [true, true]} : vector<16x32xbf16>, memref<1x16x32xbf16>
      %src = memref.subview %rhs[%b, %k, 0] [1, 32, 32] [1, 1, 1] : memref<4x64x32xbf16> to memref<1x32x32xbf16, strided<[2048, 32, 1], offset: ?>>
      memref.copy %src, %bufB : memref<1x32x32xbf16, strided<[2048, 32, 1], offset: ?>> to memref<1x32x32xbf16>
      %a = vector.transfer_read %bufA[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<1x16x32xbf16>, vector<1x16x32xbf16>
      %b0 = vector.transfer_read %bufB[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<1x32x32xbf16>, vector<1x32x16xbf16>
      %b1 = vector.transfer_read %bufB[%c0, %c0, %c16], %pad {in_bounds = [true, true, true]} : memref<1x32x32xbf16>, vector<1x32x16xbf16>
      %d0 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %a, %b0, %a0 : vector<1x16x32xbf16>, vector<1x32x16xbf16> into vector<16x16xf32>
      %d1 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
              %a, %b1, %a1 : vector<1x16x32xbf16>, vector<1x32x16xbf16> into vector<16x16xf32>
      scf.yield %d0, %d1 : vector<16x16xf32>, vector<16x16xf32>
    }
    scf.yield %s#0, %s#1 : vector<16x16xf32>, vector<16x16xf32>
  }
  %t0 = arith.truncf %r#0 : vector<16x16xf32> to vector<16x16xbf16>
  %t1 = arith.truncf %r#1 : vector<16x16xf32> to vector<16x16xbf16>
  vector.transfer_write %t0, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xbf16>, memref<16x32xbf16>
  vector.transfer_write %t1, %out[%c0, %c16] {in_bounds = [true, true]} : vector<16x16xbf16>, memref<16x32xbf16>
  return
}

// CHECK-LABEL: @online_packing_bf16_operand_producers(
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG: %[[C32:.+]] = arith.constant 32 : index
// CHECK-DAG: %[[BUFA:.+]] = memref.alloca() : memref<1x16x32xbf16>
// CHECK-DAG: %[[BUFB:.+]] = memref.alloca() : memref<1x32x32xbf16>
// CHECK: %[[Z0:.+]] = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: %[[Z1:.+]] = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK: %[[PACKED:.+]] = memref.alloca() : memref<2x32x32xbf16>
// CHECK: %[[RES:.+]]:2 = scf.for {{.*}} iter_args(%[[O0:.+]] = %[[Z0]], %[[O1:.+]] = %[[Z1]]) -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: %[[INNER:.+]]:2 = scf.for {{.*}} iter_args(%[[A0:.+]] = %[[O0]], %[[A1:.+]] = %[[O1]]) -> (!x86.amx.tile<16x16xf32>, !x86.amx.tile<16x16xf32>) {
// CHECK: vector.transfer_write {{.*}}, %[[BUFA]]
// CHECK: memref.copy {{.*}}, %[[BUFB]]
// CHECK: scf.for %[[ROW:.+]] = %[[C0]] to %[[C32]] step %[[C2]] {
// CHECK: vector.transfer_read %[[BUFB]][%[[C0]], %[[ROW]], %[[C0]]], {{.*}} : memref<1x32x32xbf16>, vector<32xbf16>
// CHECK: vector.transfer_read %[[BUFB]]{{.*}} : memref<1x32x32xbf16>, vector<32xbf16>
// CHECK: vector.shuffle
// CHECK: vector.shuffle
// CHECK: vector.store {{.*}}, %[[PACKED]][%[[C0]], {{.*}}, %[[C0]]]
// CHECK: vector.store {{.*}}, %[[PACKED]][%[[C0]], {{.*}}, %[[C0]]]
// CHECK: }
// CHECK: %[[B0:.+]] = x86.amx.tile_load %[[PACKED]][%[[C0]], %[[C0]], %[[C0]]] : memref<2x32x32xbf16> into !x86.amx.tile<16x32xbf16>
// CHECK: %[[B1:.+]] = x86.amx.tile_load %[[PACKED]][%[[C0]], %[[C16]], %[[C0]]] : memref<2x32x32xbf16> into !x86.amx.tile<16x32xbf16>
// CHECK: %[[A:.+]] = x86.amx.tile_load %[[BUFA]][%[[C0]], %[[C0]], %[[C0]]] : memref<1x16x32xbf16> into !x86.amx.tile<16x32xbf16>
// CHECK: %[[D0:.+]] = x86.amx.tile_mulf %[[A]], %[[B0]], %[[A0]]
// CHECK: %[[D1:.+]] = x86.amx.tile_mulf %[[A]], %[[B1]], %[[A1]]
// CHECK: scf.yield %[[D0]], %[[D1]]
// CHECK: scf.yield %[[INNER]]#0, %[[INNER]]#1
// CHECK: %[[RESBUF:.+]] = memref.alloca() : memref<16x32xf32>
// CHECK: x86.amx.tile_store %[[RESBUF]][%[[C0]], %[[C0]]], %[[RES]]#0
// CHECK: x86.amx.tile_store %[[RESBUF]][%[[C0]], %[[C16]]], %[[RES]]#1
// CHECK: vector.shuffle
// CHECK: vector.shuffle
// CHECK: %[[V0:.+]] = vector.transfer_read %[[RESBUF]][%[[C0]], %[[C0]]]
// CHECK: %[[V1:.+]] = vector.transfer_read %[[RESBUF]][%[[C0]], %[[C16]]]
// CHECK: arith.truncf %[[V0]]
// CHECK: arith.truncf %[[V1]]
// CHECK-NOT: vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The loop body has to be cloned, but the accumulator iter_arg has another
// use, so it can't be carried as a tile.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @negative_cloned_loop_acc_other_use(%lhs: memref<16x64x4xi8>, %rhs: memref<64x16x4xi8>, %out: memref<16x16xi32>, %dbg: memref<16x16xi32>) {
  %zero = arith.constant dense<0> : vector<16x16xi32>
  %pad = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %r = scf.for %k = %c0 to %c64 step %c16 iter_args(%acc = %zero) -> (vector<16x16xi32>) {
    vector.transfer_write %acc, %dbg[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x16xi32>
    %lhs_tile = memref.subview %lhs[0, %k, 0] [16, 16, 4] [1, 1, 1] : memref<16x64x4xi8> to memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
    %rhs_tile = memref.subview %rhs[%k, 0, 0] [16, 16, 4] [1, 1, 1] : memref<64x16x4xi8> to memref<16x16x4xi8, strided<[64, 4, 1], offset: ?>>
    %a = vector.transfer_read %lhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %b = vector.transfer_read %rhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[64, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %d = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b, %acc : vector<16x16x4xi8>, vector<16x16x4xi8> into vector<16x16xi32>
    scf.yield %d : vector<16x16xi32>
  }
  vector.transfer_write %r, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x16xi32>
  return
}

// CHECK-LABEL: @negative_cloned_loop_acc_other_use
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The RHS pair is read at a non-zero N offset of a wider subview, but packing
// assumes it at the origin.

!vecA = vector<16x32xbf16>
!vecB = vector<32x16xbf16>
!vecC = vector<16x16xf32>
!memrefA = memref<16x32xbf16, strided<[96, 1], offset: ?>>
!memrefB = memref<32x64xbf16, strided<[128, 1], offset: ?>>

#map = affine_map<(d1, d2, d3) -> (d1, d3)>
#map1 = affine_map<(d1, d2, d3) -> (d3, d2)>
#map2 = affine_map<(d1, d2, d3) -> (d1, d2)>

func.func @negative_online_packing_bf16_rhs_pair_offset(%arg0: memref<16x96xbf16>, %arg1: memref<96x128xbf16>) -> (!vecC, !vecC) {
  %1 = ub.poison : bf16
  %zero = arith.constant dense<0.0> : !vecC
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c48 = arith.constant 48 : index
  %c96 = arith.constant 96 : index
  %r:2 = scf.for %k = %c0 to %c96 step %c32 iter_args(%a0 = %zero, %a1 = %zero) -> (!vecC, !vecC) {
    %subview_0 = memref.subview %arg0[0, %k] [16, 32] [1, 1] :
          memref<16x96xbf16> to !memrefA
    %subview_1 = memref.subview %arg1[%k, 0] [32, 64] [1, 1] :
          memref<96x128xbf16> to !memrefB
    %8 = vector.transfer_read %subview_0[%c0, %c0], %1 {in_bounds = [true, true]} :
          !memrefA, !vecA
    %10 = vector.transfer_read %subview_1[%c0, %c32], %1 {in_bounds = [true, true]} :
          !memrefB, !vecB
    %11 = vector.transfer_read %subview_1[%c0, %c48], %1 {in_bounds = [true, true]} :
          !memrefB, !vecB
    %12 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
          ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
          %8, %10, %a0 : !vecA, !vecB into !vecC
    %13 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types =
          ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
          %8, %11, %a1 : !vecA, !vecB into !vecC
    scf.yield %12, %13 : !vecC, !vecC
  }
  return %r#0, %r#1 : !vecC, !vecC
}

// CHECK-LABEL: @negative_online_packing_bf16_rhs_pair_offset
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The LHS is read with a permutation map, which a tile load can't reproduce.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#perm = affine_map<(d0, d1, d2) -> (d1, d0, d2)>
func.func @negative_vnni_int8_permuted_read(%lhs: memref<16x64x4xi8>, %rhs: memref<64x16x4xi8>, %out: memref<16x16xi32>) {
  %zero = arith.constant dense<0> : vector<16x16xi32>
  %pad = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %r = scf.for %k = %c0 to %c64 step %c16 iter_args(%acc = %zero) -> (vector<16x16xi32>) {
    %lhs_tile = memref.subview %lhs[0, %k, 0] [16, 16, 4] [1, 1, 1] : memref<16x64x4xi8> to memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
    %rhs_tile = memref.subview %rhs[%k, 0, 0] [16, 16, 4] [1, 1, 1] : memref<64x16x4xi8> to memref<16x16x4xi8, strided<[64, 4, 1], offset: ?>>
    %a = vector.transfer_read %lhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true], permutation_map = #perm} : memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %b = vector.transfer_read %rhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[64, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %d = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b, %acc : vector<16x16x4xi8>, vector<16x16x4xi8> into vector<16x16xi32>
    scf.yield %d : vector<16x16xi32>
  }
  vector.transfer_write %r, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x16xi32>
  return
}

// CHECK-LABEL: @negative_vnni_int8_permuted_read
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The RHS VNNI groups aren't contiguous across N, so they can't be collapsed
// into tile rows.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @negative_vnni_int8_strided_rhs(%lhs: memref<16x64x4xi8>, %rhs: memref<64x32x4xi8>, %out: memref<16x16xi32>) {
  %zero = arith.constant dense<0> : vector<16x16xi32>
  %pad = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %r = scf.for %k = %c0 to %c64 step %c16 iter_args(%acc = %zero) -> (vector<16x16xi32>) {
    %lhs_tile = memref.subview %lhs[0, %k, 0] [16, 16, 4] [1, 1, 1] : memref<16x64x4xi8> to memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>
    %rhs_tile = memref.subview %rhs[%k, 0, 0] [16, 16, 4] [1, 2, 1] : memref<64x32x4xi8> to memref<16x16x4xi8, strided<[128, 8, 1], offset: ?>>
    %a = vector.transfer_read %lhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[256, 4, 1], offset: ?>>, vector<16x16x4xi8>
    %b = vector.transfer_read %rhs_tile[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x4xi8, strided<[128, 8, 1], offset: ?>>, vector<16x16x4xi8>
    %d = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b, %acc : vector<16x16x4xi8>, vector<16x16x4xi8> into vector<16x16xi32>
    scf.yield %d : vector<16x16xi32>
  }
  vector.transfer_write %r, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xi32>, memref<16x16xi32>
  return
}

// CHECK-LABEL: @negative_vnni_int8_strided_rhs
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The RHS of the sibling contraction isn't read from memory.

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
func.func @negative_sibling_rhs_not_read(%lhs: memref<16x96xbf16>, %rhs: memref<96x32xbf16>, %b1: vector<32x16xbf16>) -> (vector<16x16xf32>, vector<16x16xf32>) {
  %pad = ub.poison : bf16
  %zero = arith.constant dense<0.0> : vector<16x16xf32>
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c96 = arith.constant 96 : index
  %r:2 = scf.for %k = %c0 to %c96 step %c32 iter_args(%a0 = %zero, %a1 = %zero) -> (vector<16x16xf32>, vector<16x16xf32>) {
    %a = vector.transfer_read %lhs[%c0, %k], %pad {in_bounds = [true, true]} : memref<16x96xbf16>, vector<16x32xbf16>
    %b0 = vector.transfer_read %rhs[%k, %c0], %pad {in_bounds = [true, true]} : memref<96x32xbf16>, vector<32x16xbf16>
    %d0 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b0, %a0 : vector<16x32xbf16>, vector<32x16xbf16> into vector<16x16xf32>
    %d1 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b1, %a1 : vector<16x32xbf16>, vector<32x16xbf16> into vector<16x16xf32>
    scf.yield %d0, %d1 : vector<16x16xf32>, vector<16x16xf32>
  }
  return %r#0, %r#1 : vector<16x16xf32>, vector<16x16xf32>
}

// CHECK-LABEL: @negative_sibling_rhs_not_read
// CHECK-NOT: x86.amx
// CHECK-COUNT-2: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Transposed operands or accumulators don't match the tile layouts.

#mapA = affine_map<(m, n, k) -> (m, k)>
#mapB = affine_map<(m, n, k) -> (k, n)>
#mapC = affine_map<(m, n, k) -> (m, n)>
#mapAt = affine_map<(m, n, k) -> (k, m)>
#mapBt = affine_map<(m, n, k) -> (n, k)>
#mapCt = affine_map<(m, n, k) -> (n, m)>

func.func @negative_transposed_rhs(%A: memref<16x32xbf16>, %Bt: memref<16x32xbf16>, %C: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %pad = ub.poison : bf16
  %padf = ub.poison : f32
  %a = vector.transfer_read %A[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x32xbf16>, vector<16x32xbf16>
  %b = vector.transfer_read %Bt[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x32xbf16>, vector<16x32xbf16>
  %c = vector.transfer_read %C[%c0, %c0], %padf {in_bounds = [true, true]} : memref<16x16xf32>, vector<16x16xf32>
  %d = vector.contract {indexing_maps = [#mapA, #mapBt, #mapC], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
         %a, %b, %c : vector<16x32xbf16>, vector<16x32xbf16> into vector<16x16xf32>
  vector.transfer_write %d, %C[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf32>, memref<16x16xf32>
  return
}

// CHECK-LABEL: @negative_transposed_rhs
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_transposed_lhs(%At: memref<32x16xbf16>, %B: memref<32x16xbf16>, %C: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %pad = ub.poison : bf16
  %padf = ub.poison : f32
  %a = vector.transfer_read %At[%c0, %c0], %pad {in_bounds = [true, true]} : memref<32x16xbf16>, vector<32x16xbf16>
  %b = vector.transfer_read %B[%c0, %c0], %pad {in_bounds = [true, true]} : memref<32x16xbf16>, vector<32x16xbf16>
  %c = vector.transfer_read %C[%c0, %c0], %padf {in_bounds = [true, true]} : memref<16x16xf32>, vector<16x16xf32>
  %d = vector.contract {indexing_maps = [#mapAt, #mapB, #mapC], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
         %a, %b, %c : vector<32x16xbf16>, vector<32x16xbf16> into vector<16x16xf32>
  vector.transfer_write %d, %C[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf32>, memref<16x16xf32>
  return
}

// CHECK-LABEL: @negative_transposed_lhs
// CHECK-NOT: x86.amx
// CHECK: vector.contract

func.func @negative_transposed_acc(%A: memref<16x32xbf16>, %B: memref<32x16xbf16>, %C: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %pad = ub.poison : bf16
  %padf = ub.poison : f32
  %a = vector.transfer_read %A[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x32xbf16>, vector<16x32xbf16>
  %b = vector.transfer_read %B[%c0, %c0], %pad {in_bounds = [true, true]} : memref<32x16xbf16>, vector<32x16xbf16>
  %c = vector.transfer_read %C[%c0, %c0], %padf {in_bounds = [true, true]} : memref<16x16xf32>, vector<16x16xf32>
  %d = vector.contract {indexing_maps = [#mapA, #mapB, #mapCt], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>}
         %a, %b, %c : vector<16x32xbf16>, vector<32x16xbf16> into vector<16x16xf32>
  vector.transfer_write %d, %C[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf32>, memref<16x16xf32>
  return
}

// CHECK-LABEL: @negative_transposed_acc
// CHECK-NOT: x86.amx
// CHECK: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// The sibling contraction doesn't combine with ADD.

#map = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d3, d2, d0)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @negative_sibling_non_add_kind(%lhs: memref<16x64x2xbf16>, %rhs: memref<64x32x2xbf16>, %out: memref<16x32xf32>) {
  %zero = arith.constant dense<0.0> : vector<16x16xf32>
  %pad = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %r:2 = scf.for %k = %c0 to %c64 step %c16 iter_args(%a0 = %zero, %a1 = %zero) -> (vector<16x16xf32>, vector<16x16xf32>) {
    %lt = memref.subview %lhs[0, %k, 0] [16, 16, 2] [1, 1, 1] : memref<16x64x2xbf16> to memref<16x16x2xbf16, strided<[128, 2, 1], offset: ?>>
    %rt = memref.subview %rhs[%k, 0, 0] [16, 32, 2] [1, 1, 1] : memref<64x32x2xbf16> to memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>
    %a = vector.transfer_read %lt[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x16x2xbf16, strided<[128, 2, 1], offset: ?>>, vector<16x16x2xbf16>
    %b0 = vector.transfer_read %rt[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>, vector<16x16x2xbf16>
    %b1 = vector.transfer_read %rt[%c0, %c16, %c0], %pad {in_bounds = [true, true, true]} : memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>, vector<16x16x2xbf16>
    %d0 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<add>}
           %a, %b0, %a0 : vector<16x16x2xbf16>, vector<16x16x2xbf16> into vector<16x16xf32>
    %d1 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel", "parallel", "reduction"], kind = #vector.kind<maxnumf>}
           %a, %b1, %a1 : vector<16x16x2xbf16>, vector<16x16x2xbf16> into vector<16x16xf32>
    scf.yield %d0, %d1 : vector<16x16xf32>, vector<16x16xf32>
  }
  vector.transfer_write %r#0, %out[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf32>, memref<16x32xf32>
  vector.transfer_write %r#1, %out[%c0, %c16] {in_bounds = [true, true]} : vector<16x16xf32>, memref<16x32xf32>
  return
}

// CHECK-LABEL: @negative_sibling_non_add_kind
// CHECK-NOT: x86.amx
// CHECK-COUNT-2: vector.contract
// CHECK-NOT: x86.amx

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_amx_dot_product
    } : !transform.any_op
    transform.yield
  }
}
