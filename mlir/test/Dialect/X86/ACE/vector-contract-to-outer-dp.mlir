// RUN: mlir-opt %s -transform-interpreter -cse -split-input-file | FileCheck %s
// RUN: mlir-opt %s -transform-interpreter -cse -split-input-file | FileCheck %s --check-prefix=SHUFFLE

!memrefA = memref<32x128x128xf8E4M3FN>
!memrefB = memref<32x128x128xf8E4M3FN>
!memrefC = memref<128x128xf32>
!subA = memref<1x32x16xf8E4M3FN, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x16x64xf8E4M3FN, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x64xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x16xf8E4M3FN>
!vecB = vector<1x16x16xf8E4M3FN>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_hf8_case3(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c48 = arith.constant 48 : index
  %0 = ub.poison : f32
  %1 = ub.poison : f8E4M3FN
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c64 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 64] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c0, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c0, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %7 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %8 = vector.transfer_read %subview[%c16, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %9 = vector.transfer_read %subview[%c16, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %10:8 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5, %arg10 = %6,
                    %arg11 = %7, %arg12 = %8, %arg13 = %9)
          -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
        %11:8 = scf.for %arg14 = %c0 to %c128 step %c16
            iter_args(%arg15 = %arg6, %arg16 = %arg7, %arg17 = %arg8,
                      %arg18 = %arg9, %arg19 = %arg10, %arg20 = %arg11,
                      %arg21 = %arg12, %arg22 = %arg13)
            -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg14]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg14, %arg4]
              [1, 16, 64] [1, 1, 1] : !memrefB to !subB
          %12 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %13 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %14 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %15 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %16 = vector.transfer_read %subview_1[%c0, %c0, %c32], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %17 = vector.transfer_read %subview_1[%c0, %c0, %c48], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %18 = vector.contract #trait %12, %14, %arg15
: !vecA, !vecB into !vecC
          %19 = vector.contract #trait %12, %15, %arg16
: !vecA, !vecB into !vecC
          %20 = vector.contract #trait %12, %16, %arg17
: !vecA, !vecB into !vecC
          %21 = vector.contract #trait %12, %17, %arg18
: !vecA, !vecB into !vecC
          %22 = vector.contract #trait %13, %14, %arg19
: !vecA, !vecB into !vecC
          %23 = vector.contract #trait %13, %15, %arg20
: !vecA, !vecB into !vecC
          %24 = vector.contract #trait %13, %16, %arg21
: !vecA, !vecB into !vecC
          %25 = vector.contract #trait %13, %17, %arg22
: !vecA, !vecB into !vecC
          scf.yield %18, %19, %20, %21, %22, %23, %24, %25
              : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %11#0, %11#1, %11#2, %11#3, %11#4, %11#5, %11#6, %11#7
            : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %10#7, %subview[%c16, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#6, %subview[%c16, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#5, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#4, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#3, %subview[%c0, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#2, %subview[%c0, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_hf8_case3
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-32:  x86.ace.tile_mulf {{.*}} : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_hf8_case3
// SHUFFLE-COUNT-88: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xi8>
!memrefB = memref<32x128x128xi8>
!memrefC = memref<128x128xi32>
!subA = memref<1x32x16xi8, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x16x32xi8, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xi32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x16xi8>
!vecB = vector<1x16x16xi8>
!vecC = vector<16x16xi32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_i8_case3(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c16
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4]
              [1, 16, 32] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_i8_case3
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-16:  x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_case3
// SHUFFLE-COUNT-64: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x2x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x2x64xbf16, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x64xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x2x16xbf16>
!vecB = vector<1x2x16xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf16_case4(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c48 = arith.constant 48 : index
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c64 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 64] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c0, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c0, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %7 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %8 = vector.transfer_read %subview[%c16, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %9 = vector.transfer_read %subview[%c16, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %10:8 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5, %arg10 = %6,
                    %arg11 = %7, %arg12 = %8, %arg13 = %9)
          -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
        %11:8 = scf.for %arg14 = %c0 to %c128 step %c2
            iter_args(%arg15 = %arg6, %arg16 = %arg7, %arg17 = %arg8,
                      %arg18 = %arg9, %arg19 = %arg10, %arg20 = %arg11,
                      %arg21 = %arg12, %arg22 = %arg13)
            -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg14, %arg3]
              [1, 2, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg14, %arg4]
              [1, 2, 64] [1, 1, 1] : !memrefB to !subB
          %12 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %13 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %14 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %15 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %16 = vector.transfer_read %subview_1[%c0, %c0, %c32], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %17 = vector.transfer_read %subview_1[%c0, %c0, %c48], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %18 = vector.contract #trait %12, %14, %arg15
: !vecA, !vecB into !vecC
          %19 = vector.contract #trait %12, %15, %arg16
: !vecA, !vecB into !vecC
          %20 = vector.contract #trait %12, %16, %arg17
: !vecA, !vecB into !vecC
          %21 = vector.contract #trait %12, %17, %arg18
: !vecA, !vecB into !vecC
          %22 = vector.contract #trait %13, %14, %arg19
: !vecA, !vecB into !vecC
          %23 = vector.contract #trait %13, %15, %arg20
: !vecA, !vecB into !vecC
          %24 = vector.contract #trait %13, %16, %arg21
: !vecA, !vecB into !vecC
          %25 = vector.contract #trait %13, %17, %arg22
: !vecA, !vecB into !vecC
          scf.yield %18, %19, %20, %21, %22, %23, %24, %25
              : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %11#0, %11#1, %11#2, %11#3, %11#4, %11#5, %11#6, %11#7
            : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %10#7, %subview[%c16, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#6, %subview[%c16, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#5, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#4, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#3, %subview[%c0, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#2, %subview[%c0, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_bf16_case4
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-8:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK:           scf.for {{.*}} = %c0 to %c4 step %c1
// CHECK-COUNT-32:  x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_case4
// SHUFFLE-COUNT-70: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xf8E4M3FN>
!memrefB = memref<32x128x128xf8E4M3FN>
!memrefC = memref<128x128xf32>
!subA = memref<1x4x32xf8E4M3FN, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x4x64xf8E4M3FN, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x64xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x4x16xf8E4M3FN>
!vecB = vector<1x4x16xf8E4M3FN>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_hf8_case4(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c48 = arith.constant 48 : index
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : f8E4M3FN
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c64 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 64] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c0, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c0, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %7 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %8 = vector.transfer_read %subview[%c16, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %9 = vector.transfer_read %subview[%c16, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %10:8 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5, %arg10 = %6,
                    %arg11 = %7, %arg12 = %8, %arg13 = %9)
          -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
        %11:8 = scf.for %arg14 = %c0 to %c128 step %c4
            iter_args(%arg15 = %arg6, %arg16 = %arg7, %arg17 = %arg8,
                      %arg18 = %arg9, %arg19 = %arg10, %arg20 = %arg11,
                      %arg21 = %arg12, %arg22 = %arg13)
            -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg14, %arg3]
              [1, 4, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg14, %arg4]
              [1, 4, 64] [1, 1, 1] : !memrefB to !subB
          %12 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %13 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %14 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %15 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %16 = vector.transfer_read %subview_1[%c0, %c0, %c32], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %17 = vector.transfer_read %subview_1[%c0, %c0, %c48], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %18 = vector.contract #trait %12, %14, %arg15
: !vecA, !vecB into !vecC
          %19 = vector.contract #trait %12, %15, %arg16
: !vecA, !vecB into !vecC
          %20 = vector.contract #trait %12, %16, %arg17
: !vecA, !vecB into !vecC
          %21 = vector.contract #trait %12, %17, %arg18
: !vecA, !vecB into !vecC
          %22 = vector.contract #trait %13, %14, %arg19
: !vecA, !vecB into !vecC
          %23 = vector.contract #trait %13, %15, %arg20
: !vecA, !vecB into !vecC
          %24 = vector.contract #trait %13, %16, %arg21
: !vecA, !vecB into !vecC
          %25 = vector.contract #trait %13, %17, %arg22
: !vecA, !vecB into !vecC
          scf.yield %18, %19, %20, %21, %22, %23, %24, %25
              : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %11#0, %11#1, %11#2, %11#3, %11#4, %11#5, %11#6, %11#7
            : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %10#7, %subview[%c16, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#6, %subview[%c16, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#5, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#4, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#3, %subview[%c0, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#2, %subview[%c0, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_hf8_case4
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-8:   x86.ace.tile_mulf {{.*}} : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_hf8_case4
// SHUFFLE-COUNT-14: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xi8>
!memrefB = memref<32x128x128xi8>
!memrefC = memref<128x128xi32>
!subA = memref<1x4x32xi8, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x4x32xi8, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xi32, strided<[128, 1], offset: ?>>
!vecA = vector<1x4x16xi8>
!vecB = vector<1x4x16xi8>
!vecC = vector<16x16xi32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_i8_case4(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c4
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3]
              [1, 4, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4]
              [1, 4, 32] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_i8_case4
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-4:   x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_case4
// SHUFFLE-COUNT-12: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x32x8xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x8xbf16, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x8xbf16>
!vecB = vector<1x16x8xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf16_case5(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c8
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10]
              [1, 32, 8] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, %arg10]
              [1, 32, 8] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_bf16_case5
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_case5
// SHUFFLE-COUNT-80: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xf8E5M2>
!memrefB = memref<32x128x128xf8E5M2>
!memrefC = memref<128x128xf32>
!subA = memref<1x32x16xf8E5M2, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x16xf8E5M2, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x16xf8E5M2>
!vecB = vector<1x16x16xf8E5M2>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf8_case5(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %0 = ub.poison : f32
  %1 = ub.poison : f8E5M2
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c16
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, %arg10]
              [1, 32, 16] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_bf8_case5
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf8_case5
// SHUFFLE-COUNT-80: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x8x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x8xbf16, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x8x16xbf16>
!vecB = vector<1x16x8xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf16_case6(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c8
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3]
              [1, 8, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, %arg10]
              [1, 32, 8] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_bf16_case6
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK:           scf.for {{.*}} = %c0 to %c4 step %c1
// CHECK-COUNT-16:  x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_case6
// SHUFFLE-COUNT-48: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xi8>
!memrefB = memref<32x128x128xi8>
!memrefC = memref<128x128xi32>
!subA = memref<1x16x32xi8, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x16xi8, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xi32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x16xi8>
!vecB = vector<1x16x16xi8>
!vecC = vector<16x16xi32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_i8_case6(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c16
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3]
              [1, 16, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, %arg10]
              [1, 32, 16] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_i8_case6
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-16:  x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_case6
// SHUFFLE-COUNT-64: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x64x128x2xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subB = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x2xbf16>
!vecB = vector<1x1x16x2xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf16_case1(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c1
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_bf16_case1
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_case1
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x32x128x4xf8E4M3FN>
!memrefB = memref<32x32x128x4xf8E4M3FN>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x4xf8E4M3FN, strided<[16384, 512, 4, 1], offset: ?>>
!subB = memref<1x1x64x4xf8E4M3FN, strided<[16384, 512, 4, 1], offset: ?>>
!subC = memref<32x64xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x4xf8E4M3FN>
!vecB = vector<1x1x16x4xf8E4M3FN>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_hf8_case1(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c48 = arith.constant 48 : index
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : f8E4M3FN
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c64 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 64] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c0, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c0, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %7 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %8 = vector.transfer_read %subview[%c16, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %9 = vector.transfer_read %subview[%c16, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %10:8 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5, %arg10 = %6,
                    %arg11 = %7, %arg12 = %8, %arg13 = %9)
          -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
        %11:8 = scf.for %arg14 = %c0 to %c32 step %c1
            iter_args(%arg15 = %arg6, %arg16 = %arg7, %arg17 = %arg8,
                      %arg18 = %arg9, %arg19 = %arg10, %arg20 = %arg11,
                      %arg21 = %arg12, %arg22 = %arg13)
            -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg14, %arg3, 0]
              [1, 1, 32, 4] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg14, %arg4, 0]
              [1, 1, 64, 4] [1, 1, 1, 1] : !memrefB to !subB
          %12 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %13 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %14 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %15 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %16 = vector.transfer_read %subview_1[%c0, %c0, %c32, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %17 = vector.transfer_read %subview_1[%c0, %c0, %c48, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %18 = vector.contract #trait %12, %14, %arg15
: !vecA, !vecB into !vecC
          %19 = vector.contract #trait %12, %15, %arg16
: !vecA, !vecB into !vecC
          %20 = vector.contract #trait %12, %16, %arg17
: !vecA, !vecB into !vecC
          %21 = vector.contract #trait %12, %17, %arg18
: !vecA, !vecB into !vecC
          %22 = vector.contract #trait %13, %14, %arg19
: !vecA, !vecB into !vecC
          %23 = vector.contract #trait %13, %15, %arg20
: !vecA, !vecB into !vecC
          %24 = vector.contract #trait %13, %16, %arg21
: !vecA, !vecB into !vecC
          %25 = vector.contract #trait %13, %17, %arg22
: !vecA, !vecB into !vecC
          scf.yield %18, %19, %20, %21, %22, %23, %24, %25
              : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %11#0, %11#1, %11#2, %11#3, %11#4, %11#5, %11#6, %11#7
            : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %10#7, %subview[%c16, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#6, %subview[%c16, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#5, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#4, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#3, %subview[%c0, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#2, %subview[%c0, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %10#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_hf8_case1
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-8:   x86.ace.tile_mulf {{.*}} : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_hf8_case1
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x32x128x4xi8>
!memrefB = memref<32x32x128x4xi8>
!memrefC = memref<128x128xi32>
!subA = memref<1x1x32x4xi8, strided<[16384, 512, 4, 1], offset: ?>>
!subB = memref<1x1x32x4xi8, strided<[16384, 512, 4, 1], offset: ?>>
!subC = memref<32x32xi32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x4xi8>
!vecB = vector<1x1x16x4xi8>
!vecC = vector<16x16xi32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_i8_case1(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c32 step %c1
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3, 0]
              [1, 1, 32, 4] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0]
              [1, 1, 32, 4] [1, 1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @brgemm_i8_case1
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-4:   x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_case1
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x64x128x2xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subB = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subC = memref<1x32x32xf32, strided<[16384, 128, 1], offset: ?>>
!vecA = vector<1x1x16x2xbf16>
!vecB = vector<1x1x16x2xbf16>
!vecC = vector<1x16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @batch_matmul_bf16_case1(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c32 step %c1 {
        %subview = memref.subview %arg2[%arg5, %arg3, %arg4]
            [1, 32, 32] [1, 1, 1] : !memrefC to !subC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %4 = vector.transfer_read %subview[%c0, %c16, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %5 = vector.transfer_read %subview[%c0, %c16, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %6:4 = scf.for %arg6 = %c0 to %c64 step %c1
            iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg6, %arg3, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefB to !subB
          %7 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.contract #trait %7, %9, %arg7 : !vecA, !vecB into !vecC
          %12 = vector.contract #trait %7, %10, %arg8 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %9, %arg9 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %8, %10, %arg10 : !vecA, !vecB into !vecC
          scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
        }
        vector.transfer_write %6#3, %subview[%c0, %c16, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#2, %subview[%c0, %c16, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#1, %subview[%c0, %c0, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#0, %subview[%c0, %c0, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
      }
    }
  }
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf16_case1
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_case1
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<64x128x2xbf16>
!memrefB = memref<64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x32x2xbf16, strided<[256, 2, 1], offset: ?>>
!subB = memref<1x32x2xbf16, strided<[256, 2, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x2xbf16>
!vecB = vector<1x16x2xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d2, d0, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d2, d1, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "reduction", "reduction"],
  kind = #vector.kind<add>
}

func.func @matmul_bf16_case1(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c64 = arith.constant 64 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c64 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %subview_0 = memref.subview %arg0[%arg5, %arg3, 0] [1, 32, 2] [1, 1, 1]
            : !memrefA to !subA
        %subview_1 = memref.subview %arg1[%arg5, %arg4, 0] [1, 32, 2] [1, 1, 1]
            : !memrefB to !subB
        %7 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
            {in_bounds = [true, true, true]} : !subA, !vecA
        %8 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
            {in_bounds = [true, true, true]} : !subA, !vecA
        %9 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
            {in_bounds = [true, true, true]} : !subB, !vecB
        %10 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
            {in_bounds = [true, true, true]} : !subB, !vecB
        %11 = vector.contract #trait %7, %9, %arg6 : !vecA, !vecB into !vecC
        %12 = vector.contract #trait %7, %10, %arg7 : !vecA, !vecB into !vecC
        %13 = vector.contract #trait %8, %9, %arg8 : !vecA, !vecB into !vecC
        %14 = vector.contract #trait %8, %10, %arg9 : !vecA, !vecB into !vecC
        scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @matmul_bf16_case1
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @matmul_bf16_case1
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xf8E5M2>
!memrefB = memref<32x128x128xf8E5M2>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x32x16xf8E5M2, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x16x64xf8E5M2, strided<[16384, 128, 1], offset: ?>>
!subC = memref<1x32x64xf32, strided<[16384, 128, 1], offset: ?>>
!vecA = vector<1x16x16xf8E5M2>
!vecB = vector<1x16x16xf8E5M2>
!vecC = vector<1x16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @batch_matmul_bf8_case3(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c48 = arith.constant 48 : index
  %0 = ub.poison : f32
  %1 = ub.poison : f8E5M2
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c64 {
      scf.for %arg5 = %c0 to %c32 step %c1 {
        %subview = memref.subview %arg2[%arg5, %arg3, %arg4]
            [1, 32, 64] [1, 1, 1] : !memrefC to !subC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %4 = vector.transfer_read %subview[%c0, %c0, %c32], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %5 = vector.transfer_read %subview[%c0, %c0, %c48], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %6 = vector.transfer_read %subview[%c0, %c16, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %7 = vector.transfer_read %subview[%c0, %c16, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %8 = vector.transfer_read %subview[%c0, %c16, %c32], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %9 = vector.transfer_read %subview[%c0, %c16, %c48], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %10:8 = scf.for %arg6 = %c0 to %c128 step %c16
            iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5,
                      %arg11 = %6, %arg12 = %7, %arg13 = %8, %arg14 = %9)
            -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg6]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4]
              [1, 16, 64] [1, 1, 1] : !memrefB to !subB
          %11 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %12 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %13 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %14 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %15 = vector.transfer_read %subview_1[%c0, %c0, %c32], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %16 = vector.transfer_read %subview_1[%c0, %c0, %c48], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %17 = vector.contract #trait %11, %13, %arg7 : !vecA, !vecB into !vecC
          %18 = vector.contract #trait %11, %14, %arg8 : !vecA, !vecB into !vecC
          %19 = vector.contract #trait %11, %15, %arg9 : !vecA, !vecB into !vecC
          %20 = vector.contract #trait %11, %16, %arg10
: !vecA, !vecB into !vecC
          %21 = vector.contract #trait %12, %13, %arg11
: !vecA, !vecB into !vecC
          %22 = vector.contract #trait %12, %14, %arg12
: !vecA, !vecB into !vecC
          %23 = vector.contract #trait %12, %15, %arg13
: !vecA, !vecB into !vecC
          %24 = vector.contract #trait %12, %16, %arg14
: !vecA, !vecB into !vecC
          scf.yield %17, %18, %19, %20, %21, %22, %23, %24
              : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
        }
        vector.transfer_write %10#7, %subview[%c0, %c16, %c48]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#6, %subview[%c0, %c16, %c32]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#5, %subview[%c0, %c16, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#4, %subview[%c0, %c16, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#3, %subview[%c0, %c0, %c48]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#2, %subview[%c0, %c0, %c32]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#1, %subview[%c0, %c0, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %10#0, %subview[%c0, %c0, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
      }
    }
  }
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf8_case3
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-32:  x86.ace.tile_mulf {{.*}} : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf8_case3
// SHUFFLE-COUNT-88: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xi8>
!memrefB = memref<32x128x128xi8>
!memrefC = memref<32x128x128xi32>
!subA = memref<1x4x32xi8, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x4x32xi8, strided<[16384, 128, 1], offset: ?>>
!subC = memref<1x32x32xi32, strided<[16384, 128, 1], offset: ?>>
!vecA = vector<1x4x16xi8>
!vecB = vector<1x4x16xi8>
!vecC = vector<1x16x16xi32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @batch_matmul_i8_case4(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : i32
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c32 step %c1 {
        %subview = memref.subview %arg2[%arg5, %arg3, %arg4]
            [1, 32, 32] [1, 1, 1] : !memrefC to !subC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %4 = vector.transfer_read %subview[%c0, %c16, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %5 = vector.transfer_read %subview[%c0, %c16, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %6:4 = scf.for %arg6 = %c0 to %c128 step %c4
            iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg6, %arg3]
              [1, 4, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4]
              [1, 4, 32] [1, 1, 1] : !memrefB to !subB
          %7 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.contract #trait %7, %9, %arg7 : !vecA, !vecB into !vecC
          %12 = vector.contract #trait %7, %10, %arg8 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %9, %arg9 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %8, %10, %arg10 : !vecA, !vecB into !vecC
          scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
        }
        vector.transfer_write %6#3, %subview[%c0, %c16, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#2, %subview[%c0, %c16, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#1, %subview[%c0, %c0, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#0, %subview[%c0, %c0, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
      }
    }
  }
  return
}

// CHECK-LABEL:     func.func @batch_matmul_i8_case4
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-4:   x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_i8_case4
// SHUFFLE-COUNT-12: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xf8E5M2>
!memrefB = memref<32x128x128xf8E5M2>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x32x16xf8E5M2, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x16xf8E5M2, strided<[16384, 128, 1], offset: ?>>
!subC = memref<1x32x32xf32, strided<[16384, 128, 1], offset: ?>>
!vecA = vector<1x16x16xf8E5M2>
!vecB = vector<1x16x16xf8E5M2>
!vecC = vector<1x16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @batch_matmul_bf8_case5(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %0 = ub.poison : f32
  %1 = ub.poison : f8E5M2
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c32 step %c1 {
        %subview = memref.subview %arg2[%arg5, %arg3, %arg4]
            [1, 32, 32] [1, 1, 1] : !memrefC to !subC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %4 = vector.transfer_read %subview[%c0, %c16, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %5 = vector.transfer_read %subview[%c0, %c16, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %6:4 = scf.for %arg6 = %c0 to %c128 step %c16
            iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg6]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, %arg6]
              [1, 32, 16] [1, 1, 1] : !memrefB to !subB
          %7 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %8 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %10 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.contract #trait %7, %9, %arg7 : !vecA, !vecB into !vecC
          %12 = vector.contract #trait %7, %10, %arg8 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %9, %arg9 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %8, %10, %arg10 : !vecA, !vecB into !vecC
          scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
        }
        vector.transfer_write %6#3, %subview[%c0, %c16, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#2, %subview[%c0, %c16, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#1, %subview[%c0, %c0, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#0, %subview[%c0, %c0, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
      }
    }
  }
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf8_case5
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf8_case5
// SHUFFLE-COUNT-80: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x8x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x8xbf16, strided<[16384, 128, 1], offset: ?>>
!subC = memref<1x32x32xf32, strided<[16384, 128, 1], offset: ?>>
!vecA = vector<1x8x16xbf16>
!vecB = vector<1x16x8xbf16>
!vecC = vector<1x16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @batch_matmul_bf16_case6(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      scf.for %arg5 = %c0 to %c32 step %c1 {
        %subview = memref.subview %arg2[%arg5, %arg3, %arg4]
            [1, 32, 32] [1, 1, 1] : !memrefC to !subC
        %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %4 = vector.transfer_read %subview[%c0, %c16, %c0], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %5 = vector.transfer_read %subview[%c0, %c16, %c16], %0
            {in_bounds = [true, true, true]} : !subC, !vecC
        %6:4 = scf.for %arg6 = %c0 to %c128 step %c8
            iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg6, %arg3]
              [1, 8, 32] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg4, %arg6]
              [1, 32, 8] [1, 1, 1] : !memrefB to !subB
          %7 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %10 = vector.transfer_read %subview_1[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.contract #trait %7, %9, %arg7 : !vecA, !vecB into !vecC
          %12 = vector.contract #trait %7, %10, %arg8 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %9, %arg9 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %8, %10, %arg10 : !vecA, !vecB into !vecC
          scf.yield %11, %12, %13, %14 : !vecC, !vecC, !vecC, !vecC
        }
        vector.transfer_write %6#3, %subview[%c0, %c16, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#2, %subview[%c0, %c16, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#1, %subview[%c0, %c0, %c16]
            {in_bounds = [true, true, true]} : !vecC, !subC
        vector.transfer_write %6#0, %subview[%c0, %c0, %c0]
            {in_bounds = [true, true, true]} : !vecC, !subC
      }
    }
  }
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf16_case6
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK:           scf.for {{.*}} = %c0 to %c4 step %c1
// CHECK-COUNT-16:  x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_case6
// SHUFFLE-COUNT-48: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Case 3 bf16 expects K=8 per contraction; K=16 must not be lowered.

!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x32x16xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x16x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x16xbf16>
!vecB = vector<1x16x16xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @negative_brgemm_bf16_case3_wrong_k(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c16
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4]
              [1, 16, 32] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @negative_brgemm_bf16_case3_wrong_k
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// FP8 tiles take their BSR scale groups from the tile column, and there are
// only four groups; N=96 (six tile columns) must not be lowered.

!memrefA = memref<32x128x128xf8E4M3FN>
!memrefB = memref<32x128x192xf8E4M3FN>
!memrefC = memref<128x192xf32>
!subA = memref<1x32x16xf8E4M3FN, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x16x96xf8E4M3FN, strided<[24576, 192, 1], offset: ?>>
!subC = memref<32x96xf32, strided<[192, 1], offset: ?>>
!vecA = vector<1x16x16xf8E4M3FN>
!vecB = vector<1x16x16xf8E4M3FN>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @negative_brgemm_hf8_case3_too_many_scale_groups(%arg0: !memrefA,
    %arg1: !memrefB, %arg2: !memrefC) {
  %0 = ub.poison : f32
  %1 = ub.poison : f8E4M3FN
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c48 = arith.constant 48 : index
  %c64 = arith.constant 64 : index
  %c80 = arith.constant 80 : index
  %c96 = arith.constant 96 : index
  %c128 = arith.constant 128 : index
  %c192 = arith.constant 192 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c192 step %c96 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 96] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c0, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c0, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6 = vector.transfer_read %subview[%c0, %c64], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %7 = vector.transfer_read %subview[%c0, %c80], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %8 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %9 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %10 = vector.transfer_read %subview[%c16, %c32], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %11 = vector.transfer_read %subview[%c16, %c48], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %12 = vector.transfer_read %subview[%c16, %c64], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %13 = vector.transfer_read %subview[%c16, %c80], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %14:12 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%a0 = %2, %a1 = %3, %a2 = %4, %a3 = %5, %a4 = %6, %a5 = %7,
                    %a6 = %8, %a7 = %9, %a8 = %10, %a9 = %11, %a10 = %12,
                    %a11 = %13)
          -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC,
              !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
        %15:12 = scf.for %arg6 = %c0 to %c128 step %c16
            iter_args(%b0 = %a0, %b1 = %a1, %b2 = %a2, %b3 = %a3, %b4 = %a4,
                      %b5 = %a5, %b6 = %a6, %b7 = %a7, %b8 = %a8, %b9 = %a9,
                      %b10 = %a10, %b11 = %a11)
            -> (!vecC, !vecC, !vecC, !vecC, !vecC, !vecC,
                !vecC, !vecC, !vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg6]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg6, %arg4]
              [1, 16, 96] [1, 1, 1] : !memrefB to !subB
          %16 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %17 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %18 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %19 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %20 = vector.transfer_read %subview_1[%c0, %c0, %c32], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %21 = vector.transfer_read %subview_1[%c0, %c0, %c48], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %22 = vector.transfer_read %subview_1[%c0, %c0, %c64], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %23 = vector.transfer_read %subview_1[%c0, %c0, %c80], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %r0 = vector.contract #trait %16, %18, %b0 : !vecA, !vecB into !vecC
          %r1 = vector.contract #trait %16, %19, %b1 : !vecA, !vecB into !vecC
          %r2 = vector.contract #trait %16, %20, %b2 : !vecA, !vecB into !vecC
          %r3 = vector.contract #trait %16, %21, %b3 : !vecA, !vecB into !vecC
          %r4 = vector.contract #trait %16, %22, %b4 : !vecA, !vecB into !vecC
          %r5 = vector.contract #trait %16, %23, %b5 : !vecA, !vecB into !vecC
          %r6 = vector.contract #trait %17, %18, %b6 : !vecA, !vecB into !vecC
          %r7 = vector.contract #trait %17, %19, %b7 : !vecA, !vecB into !vecC
          %r8 = vector.contract #trait %17, %20, %b8 : !vecA, !vecB into !vecC
          %r9 = vector.contract #trait %17, %21, %b9 : !vecA, !vecB into !vecC
          %r10 = vector.contract #trait %17, %22, %b10 : !vecA, !vecB into !vecC
          %r11 = vector.contract #trait %17, %23, %b11 : !vecA, !vecB into !vecC
          scf.yield %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9, %r10, %r11
              : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC,
                !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %15#0, %15#1, %15#2, %15#3, %15#4, %15#5, %15#6, %15#7,
                  %15#8, %15#9, %15#10, %15#11
            : !vecC, !vecC, !vecC, !vecC, !vecC, !vecC,
              !vecC, !vecC, !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %14#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#2, %subview[%c0, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#3, %subview[%c0, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#4, %subview[%c0, %c64]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#5, %subview[%c0, %c80]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#6, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#7, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#8, %subview[%c16, %c32]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#9, %subview[%c16, %c48]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#10, %subview[%c16, %c64]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %14#11, %subview[%c16, %c80]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}

// CHECK-LABEL:     func.func @negative_brgemm_hf8_case3_too_many_scale_groups
// CHECK-NOT:       x86.ace
// CHECK-COUNT-12:  vector.contract
// CHECK-NOT:       x86.ace

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Epilogue ops between the contraction result and its store are kept.

!memrefA = memref<32x64x128x2xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subB = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x2xbf16>
!vecB = vector<1x1x16x2xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf16_case1_epilogue(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant dense<0.0> : !vecC
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %2 = vector.transfer_read %subview[%c0, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %3 = vector.transfer_read %subview[%c0, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c1
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      %e3 = arith.maximumf %6#3, %z : !vecC
      vector.transfer_write %e3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      %e2 = arith.maximumf %6#2, %z : !vecC
      vector.transfer_write %e2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      %e1 = arith.maximumf %6#1, %z : !vecC
      vector.transfer_write %e1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      %e0 = arith.maximumf %6#0, %z : !vecC
      vector.transfer_write %e0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}



// CHECK-LABEL:     func.func @brgemm_bf16_case1_epilogue
// CHECK-COUNT-4:   x86.ace.tile_mulf
// CHECK-COUNT-4:   arith.addf {{.*}} : vector<16xf32>
// CHECK-COUNT-4:   arith.maximumf
// CHECK-NOT:       vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Zero-initialized accumulators are stored row by row in place of each result write.

!memrefA = memref<32x64x128x2xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subB = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x2xbf16>
!vecB = vector<1x1x16x2xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_bf16_case1_zero_acc(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant dense<0.0> : !vecC
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %z, %arg7 = %z, %arg8 = %z, %arg9 = %z)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c1
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}



// CHECK-LABEL:     func.func @brgemm_bf16_case1_zero_acc
// CHECK:           %[[SUB:.+]] = memref.subview %arg2
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4:   x86.ace.tile_mulf
// CHECK-NOT:       memref.alloca
// CHECK-COUNT-4:   vector.store %{{.+}}, %[[SUB]][
// CHECK-NOT:       vector.transfer_write
// CHECK-NOT:       vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Zero-initialized accumulators with a B column fix-up are staged without adding C.

!memrefA = memref<32x128x128xi8>
!memrefB = memref<32x128x128xi8>
!memrefC = memref<128x128xi32>
!subA = memref<1x32x16xi8, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x16x32xi8, strided<[16384, 128, 1], offset: ?>>
!subC = memref<32x32xi32, strided<[128, 1], offset: ?>>
!vecA = vector<1x16x16xi8>
!vecB = vector<1x16x16xi8>
!vecC = vector<16x16xi32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @brgemm_i8_case3_zero_acc(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %0 = ub.poison : i32
  %z = arith.constant dense<0> : !vecC
  %1 = ub.poison : i8
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %z, %arg7 = %z, %arg8 = %z, %arg9 = %z)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c16
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg3, %arg10]
              [1, 32, 16] [1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4]
              [1, 16, 32] [1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
              {in_bounds = [true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16], %1
              {in_bounds = [true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}



// CHECK-LABEL:     func.func @brgemm_i8_case3_zero_acc
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-16:  x86.ace.tile_muli
// CHECK-COUNT-4:   memref.alloca() : memref<16x16xi32>
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       arith.addi {{.*}} : vector<16xi32>
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_case3_zero_acc
// SHUFFLE-COUNT-64: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Results that are not written to memory are forwarded from the staging buffers.

!memrefA = memref<32x64x128x2xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subB = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x2xbf16>
!vecB = vector<1x1x16x2xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @matmul_bf16_case1_result_not_written(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) -> (!vecC, !vecC, !vecC, !vecC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant dense<0.0> : !vecC
  %arg3 = arith.constant 0 : index
  %arg4 = arith.constant 0 : index
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %z, %arg7 = %z, %arg8 = %z, %arg9 = %z)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c1
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
  return %6#0, %6#1, %6#2, %6#3 : !vecC, !vecC, !vecC, !vecC
}



// CHECK-LABEL:     func.func @matmul_bf16_case1_result_not_written
// CHECK-COUNT-4:   x86.ace.tile_mulf
// CHECK-COUNT-4:   memref.alloca() : memref<16x16xf32>
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       arith.addf
// CHECK:           return {{.*}} : vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>, vector<16x16xf32>
// CHECK-NOT:       vector.contract

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Zero-initialized and memory accumulators can not be mixed.

!memrefA = memref<32x64x128x2xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subB = memref<1x1x32x2xbf16, strided<[16384, 256, 2, 1], offset: ?>>
!subC = memref<32x32xf32, strided<[128, 1], offset: ?>>
!vecA = vector<1x1x16x2xbf16>
!vecB = vector<1x1x16x2xbf16>
!vecC = vector<16x16xf32>

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2, d4)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["reduction", "parallel", "parallel", "reduction",
                    "reduction"],
  kind = #vector.kind<add>
}

func.func @negative_brgemm_bf16_case1_mixed_acc(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant dense<0.0> : !vecC
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %4 = vector.transfer_read %subview[%c16, %c0], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %5 = vector.transfer_read %subview[%c16, %c16], %0
          {in_bounds = [true, true]} : !subC, !vecC
      %6:4 = scf.for %arg5 = %c0 to %c32 step %c1
          iter_args(%arg6 = %z, %arg7 = %z, %arg8 = %4, %arg9 = %5)
          -> (!vecC, !vecC, !vecC, !vecC) {
        %7:4 = scf.for %arg10 = %c0 to %c64 step %c1
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %subview_0 = memref.subview %arg0[%arg5, %arg10, %arg3, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefA to !subA
          %subview_1 = memref.subview %arg1[%arg5, %arg10, %arg4, 0]
              [1, 1, 32, 2] [1, 1, 1, 1] : !memrefB to !subB
          %8 = vector.transfer_read %subview_0[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %9 = vector.transfer_read %subview_0[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subA, !vecA
          %10 = vector.transfer_read %subview_1[%c0, %c0, %c0, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %11 = vector.transfer_read %subview_1[%c0, %c0, %c16, %c0], %1
              {in_bounds = [true, true, true, true]} : !subB, !vecB
          %12 = vector.contract #trait %8, %10, %arg11 : !vecA, !vecB into !vecC
          %13 = vector.contract #trait %8, %11, %arg12 : !vecA, !vecB into !vecC
          %14 = vector.contract #trait %9, %10, %arg13 : !vecA, !vecB into !vecC
          %15 = vector.contract #trait %9, %11, %arg14 : !vecA, !vecB into !vecC
          scf.yield %12, %13, %14, %15 : !vecC, !vecC, !vecC, !vecC
        }
        scf.yield %7#0, %7#1, %7#2, %7#3 : !vecC, !vecC, !vecC, !vecC
      }
      vector.transfer_write %6#3, %subview[%c16, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#2, %subview[%c16, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}



// CHECK-LABEL:     func.func @negative_brgemm_bf16_case1_mixed_acc
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg1: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %arg1
        : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.x86.vector_contract_to_ace_outer_product
    } : !transform.any_op
    transform.yield
  }
}
