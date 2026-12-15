// RUN: mlir-opt %s -transform-interpreter -cse -split-input-file | FileCheck %s
// RUN: mlir-opt %s -transform-interpreter -cse -split-input-file | FileCheck %s --check-prefix=SHUFFLE
// RUN: mlir-opt %s -transform-interpreter -cse -split-input-file | FileCheck %s --check-prefix=DETAIL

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

func.func @brgemm_hf8_A_flat_B_flat(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_hf8_A_flat_B_flat
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-32:  x86.ace.tile_mulf {{.*}} : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_hf8_A_flat_B_flat
// SHUFFLE-COUNT-88: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

// DETAIL-LABEL: func.func @brgemm_hf8_A_flat_B_flat
// DETAIL: vector.shuffle {{.*}} [0, 1, 2, 3, 64, 65, 66, 67, 4, 5, 6, 7, 68, 69, 70, 71, 16, 17, 18, 19, 80, 81, 82, 83, 20, 21, 22, 23, 84, 85, 86, 87, 32, 33, 34, 35, 96, 97, 98, 99, 36, 37, 38, 39, 100, 101, 102, 103, 48, 49, 50, 51, 112, 113, 114, 115, 52, 53, 54, 55, 116, 117, 118, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 10, 11, 72, 73, 74, 75, 12, 13, 14, 15, 76, 77, 78, 79, 24, 25, 26, 27, 88, 89, 90, 91, 28, 29, 30, 31, 92, 93, 94, 95, 40, 41, 42, 43, 104, 105, 106, 107, 44, 45, 46, 47, 108, 109, 110, 111, 56, 57, 58, 59, 120, 121, 122, 123, 60, 61, 62, 63, 124, 125, 126, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 64, 65, 66, 67, 4, 5, 6, 7, 68, 69, 70, 71, 16, 17, 18, 19, 80, 81, 82, 83, 20, 21, 22, 23, 84, 85, 86, 87, 32, 33, 34, 35, 96, 97, 98, 99, 36, 37, 38, 39, 100, 101, 102, 103, 48, 49, 50, 51, 112, 113, 114, 115, 52, 53, 54, 55, 116, 117, 118, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 10, 11, 72, 73, 74, 75, 12, 13, 14, 15, 76, 77, 78, 79, 24, 25, 26, 27, 88, 89, 90, 91, 28, 29, 30, 31, 92, 93, 94, 95, 40, 41, 42, 43, 104, 105, 106, 107, 44, 45, 46, 47, 108, 109, 110, 111, 56, 57, 58, 59, 120, 121, 122, 123, 60, 61, 62, 63, 124, 125, 126, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 64, 65, 66, 67, 68, 69, 70, 71, 16, 17, 18, 19, 20, 21, 22, 23, 80, 81, 82, 83, 84, 85, 86, 87, 32, 33, 34, 35, 36, 37, 38, 39, 96, 97, 98, 99, 100, 101, 102, 103, 48, 49, 50, 51, 52, 53, 54, 55, 112, 113, 114, 115, 116, 117, 118, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15, 72, 73, 74, 75, 76, 77, 78, 79, 24, 25, 26, 27, 28, 29, 30, 31, 88, 89, 90, 91, 92, 93, 94, 95, 40, 41, 42, 43, 44, 45, 46, 47, 104, 105, 106, 107, 108, 109, 110, 111, 56, 57, 58, 59, 60, 61, 62, 63, 120, 121, 122, 123, 124, 125, 126, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 64, 65, 66, 67, 68, 69, 70, 71, 16, 17, 18, 19, 20, 21, 22, 23, 80, 81, 82, 83, 84, 85, 86, 87, 32, 33, 34, 35, 36, 37, 38, 39, 96, 97, 98, 99, 100, 101, 102, 103, 48, 49, 50, 51, 52, 53, 54, 55, 112, 113, 114, 115, 116, 117, 118, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15, 72, 73, 74, 75, 76, 77, 78, 79, 24, 25, 26, 27, 28, 29, 30, 31, 88, 89, 90, 91, 92, 93, 94, 95, 40, 41, 42, 43, 44, 45, 46, 47, 104, 105, 106, 107, 108, 109, 110, 111, 56, 57, 58, 59, 60, 61, 62, 63, 120, 121, 122, 123, 124, 125, 126, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL: vector.shuffle {{.*}} [0, 64, 1, 65, 2, 66, 3, 67, 4, 68, 5, 69, 6, 70, 7, 71, 16, 80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85, 22, 86, 23, 87, 32, 96, 33, 97, 34, 98, 35, 99, 36, 100, 37, 101, 38, 102, 39, 103, 48, 112, 49, 113, 50, 114, 51, 115, 52, 116, 53, 117, 54, 118, 55, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 72, 9, 73, 10, 74, 11, 75, 12, 76, 13, 77, 14, 78, 15, 79, 24, 88, 25, 89, 26, 90, 27, 91, 28, 92, 29, 93, 30, 94, 31, 95, 40, 104, 41, 105, 42, 106, 43, 107, 44, 108, 45, 109, 46, 110, 47, 111, 56, 120, 57, 121, 58, 122, 59, 123, 60, 124, 61, 125, 62, 126, 63, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 64, 1, 65, 2, 66, 3, 67, 4, 68, 5, 69, 6, 70, 7, 71, 16, 80, 17, 81, 18, 82, 19, 83, 20, 84, 21, 85, 22, 86, 23, 87, 32, 96, 33, 97, 34, 98, 35, 99, 36, 100, 37, 101, 38, 102, 39, 103, 48, 112, 49, 113, 50, 114, 51, 115, 52, 116, 53, 117, 54, 118, 55, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 72, 9, 73, 10, 74, 11, 75, 12, 76, 13, 77, 14, 78, 15, 79, 24, 88, 25, 89, 26, 90, 27, 91, 28, 92, 29, 93, 30, 94, 31, 95, 40, 104, 41, 105, 42, 106, 43, 107, 44, 108, 45, 109, 46, 110, 47, 111, 56, 120, 57, 121, 58, 122, 59, 123, 60, 124, 61, 125, 62, 126, 63, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 64, 65, 2, 3, 66, 67, 4, 5, 68, 69, 6, 7, 70, 71, 16, 17, 80, 81, 18, 19, 82, 83, 20, 21, 84, 85, 22, 23, 86, 87, 32, 33, 96, 97, 34, 35, 98, 99, 36, 37, 100, 101, 38, 39, 102, 103, 48, 49, 112, 113, 50, 51, 114, 115, 52, 53, 116, 117, 54, 55, 118, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 72, 73, 10, 11, 74, 75, 12, 13, 76, 77, 14, 15, 78, 79, 24, 25, 88, 89, 26, 27, 90, 91, 28, 29, 92, 93, 30, 31, 94, 95, 40, 41, 104, 105, 42, 43, 106, 107, 44, 45, 108, 109, 46, 47, 110, 111, 56, 57, 120, 121, 58, 59, 122, 123, 60, 61, 124, 125, 62, 63, 126, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 64, 65, 2, 3, 66, 67, 4, 5, 68, 69, 6, 7, 70, 71, 16, 17, 80, 81, 18, 19, 82, 83, 20, 21, 84, 85, 22, 23, 86, 87, 32, 33, 96, 97, 34, 35, 98, 99, 36, 37, 100, 101, 38, 39, 102, 103, 48, 49, 112, 113, 50, 51, 114, 115, 52, 53, 116, 117, 54, 55, 118, 119] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 72, 73, 10, 11, 74, 75, 12, 13, 76, 77, 14, 15, 78, 79, 24, 25, 88, 89, 26, 27, 90, 91, 28, 29, 92, 93, 30, 31, 94, 95, 40, 41, 104, 105, 42, 43, 106, 107, 44, 45, 108, 109, 46, 47, 110, 111, 56, 57, 120, 121, 58, 59, 122, 123, 60, 61, 124, 125, 62, 63, 126, 127] : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>
// DETAIL: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27] : vector<16xf32>, vector<16xf32>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31] : vector<16xf32>, vector<16xf32>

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

func.func @brgemm_bf16_A_flat_trans_B_flat(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_bf16_A_flat_trans_B_flat
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-8:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK:           scf.for {{.*}} = %c0 to %c4 step %c1
// CHECK-COUNT-32:  x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_A_flat_trans_B_flat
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

func.func @brgemm_i8_A_flat_trans_B_flat(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_i8_A_flat_trans_B_flat
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-4:   x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_A_flat_trans_B_flat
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

func.func @brgemm_bf16_A_flat_B_flat_trans(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_bf16_A_flat_B_flat_trans
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_A_flat_B_flat_trans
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

func.func @brgemm_bf8_A_flat_B_flat_trans(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_bf8_A_flat_B_flat_trans
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf8_A_flat_B_flat_trans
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

func.func @brgemm_bf16_A_flat_trans_B_flat_trans(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_bf16_A_flat_trans_B_flat_trans
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK:           scf.for {{.*}} = %c0 to %c4 step %c1
// CHECK-COUNT-16:  x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_A_flat_trans_B_flat_trans
// SHUFFLE-COUNT-48: vector.shuffle
// SHUFFLE-NOT:      vector.shuffle

// DETAIL-LABEL: func.func @brgemm_bf16_A_flat_trans_B_flat_trans
// DETAIL: vector.shuffle {{.*}} [0, 1, 32, 33, 2, 3, 34, 35, 8, 9, 40, 41, 10, 11, 42, 43, 16, 17, 48, 49, 18, 19, 50, 51, 24, 25, 56, 57, 26, 27, 58, 59] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 5, 36, 37, 6, 7, 38, 39, 12, 13, 44, 45, 14, 15, 46, 47, 20, 21, 52, 53, 22, 23, 54, 55, 28, 29, 60, 61, 30, 31, 62, 63] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 32, 33, 2, 3, 34, 35, 8, 9, 40, 41, 10, 11, 42, 43, 16, 17, 48, 49, 18, 19, 50, 51, 24, 25, 56, 57, 26, 27, 58, 59] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 5, 36, 37, 6, 7, 38, 39, 12, 13, 44, 45, 14, 15, 46, 47, 20, 21, 52, 53, 22, 23, 54, 55, 28, 29, 60, 61, 30, 31, 62, 63] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 32, 33, 34, 35, 8, 9, 10, 11, 40, 41, 42, 43, 16, 17, 18, 19, 48, 49, 50, 51, 24, 25, 26, 27, 56, 57, 58, 59] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 5, 6, 7, 36, 37, 38, 39, 12, 13, 14, 15, 44, 45, 46, 47, 20, 21, 22, 23, 52, 53, 54, 55, 28, 29, 30, 31, 60, 61, 62, 63] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [0, 1, 2, 3, 32, 33, 34, 35, 8, 9, 10, 11, 40, 41, 42, 43, 16, 17, 18, 19, 48, 49, 50, 51, 24, 25, 26, 27, 56, 57, 58, 59] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 5, 6, 7, 36, 37, 38, 39, 12, 13, 14, 15, 44, 45, 46, 47, 20, 21, 22, 23, 52, 53, 54, 55, 28, 29, 30, 31, 60, 61, 62, 63] : vector<32xbf16>, vector<32xbf16>
// DETAIL: vector.shuffle {{.*}} [0, 32, 1, 33, 2, 34, 3, 35, 8, 40, 9, 41, 10, 42, 11, 43, 16, 48, 17, 49, 18, 50, 19, 51, 24, 56, 25, 57, 26, 58, 27, 59] : vector<32xbf16>, vector<32xbf16>
// DETAIL-NEXT: vector.shuffle {{.*}} [4, 36, 5, 37, 6, 38, 7, 39, 12, 44, 13, 45, 14, 46, 15, 47, 20, 52, 21, 53, 22, 54, 23, 55, 28, 60, 29, 61, 30, 62, 31, 63] : vector<32xbf16>, vector<32xbf16>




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

func.func @brgemm_i8_A_flat_trans_B_flat_trans(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_i8_A_flat_trans_B_flat_trans
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-16:  x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_A_flat_trans_B_flat_trans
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

func.func @brgemm_bf16_A_vnni_trans_B_vnni(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_bf16_A_vnni_trans_B_vnni
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_A_vnni_trans_B_vnni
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

func.func @brgemm_hf8_A_vnni_trans_B_vnni(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @brgemm_hf8_A_vnni_trans_B_vnni
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-8:   x86.ace.tile_mulf {{.*}} : vector<64xf8E4M3FN>, vector<64xf8E4M3FN>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_hf8_A_vnni_trans_B_vnni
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

func.func @matmul_bf16_A_vnni_trans_B_vnni(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @matmul_bf16_A_vnni_trans_B_vnni
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-4:   x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @matmul_bf16_A_vnni_trans_B_vnni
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

func.func @batch_matmul_bf8_A_flat_B_flat(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @batch_matmul_bf8_A_flat_B_flat
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-8:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-32:  x86.ace.tile_mulf {{.*}} : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-8:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf8_A_flat_B_flat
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

func.func @batch_matmul_i8_A_flat_trans_B_flat(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @batch_matmul_i8_A_flat_trans_B_flat
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-4:   x86.ace.tile_muli {{.*}} : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
// CHECK-NOT:       x86.ace.tile_muli
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_i8_A_flat_trans_B_flat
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

func.func @batch_matmul_bf8_A_flat_B_flat_trans(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @batch_matmul_bf8_A_flat_B_flat_trans
// CHECK:           x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf8_A_flat_B_flat_trans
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

func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans
// CHECK-NOT:       x86.ace.block_scale_init
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
// CHECK-COUNT-16:  x86.ace.tile_mulf {{.*}} : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
// CHECK-NOT:       x86.ace.tile_mulf
// CHECK:           scf.for {{.*}} = %c0 to %c4 step %c1
// CHECK-COUNT-16:  x86.amx.tile_mov_row
// CHECK-NOT:       x86.amx.tile_mov_row
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans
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

func.func @negative_brgemm_bf16_A_flat_B_flat_wrong_k(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @negative_brgemm_bf16_A_flat_B_flat_wrong_k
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

func.func @negative_brgemm_hf8_A_flat_B_flat_too_many_scale_groups(%arg0: !memrefA,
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

// CHECK-LABEL:     func.func @negative_brgemm_hf8_A_flat_B_flat_too_many_scale_groups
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

func.func @brgemm_bf16_A_vnni_trans_B_vnni_epilogue(%arg0: !memrefA, %arg1: !memrefB,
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



// CHECK-LABEL:     func.func @brgemm_bf16_A_vnni_trans_B_vnni_epilogue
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

func.func @brgemm_bf16_A_vnni_trans_B_vnni_zero_acc(%arg0: !memrefA, %arg1: !memrefB,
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



// CHECK-LABEL:     func.func @brgemm_bf16_A_vnni_trans_B_vnni_zero_acc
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

func.func @brgemm_i8_A_flat_B_flat_zero_acc(%arg0: !memrefA, %arg1: !memrefB,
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



// CHECK-LABEL:     func.func @brgemm_i8_A_flat_B_flat_zero_acc
// CHECK-COUNT-4:   x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
// CHECK-COUNT-16:  x86.ace.tile_muli
// CHECK-COUNT-4:   memref.alloca() : memref<16x16xi32>
// CHECK-COUNT-4:   x86.amx.tile_mov_row
// CHECK-NOT:       arith.addi {{.*}} : vector<16xi32>
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_i8_A_flat_B_flat_zero_acc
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

func.func @matmul_bf16_A_vnni_trans_B_vnni_result_not_written(%arg0: !memrefA, %arg1: !memrefB,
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



// CHECK-LABEL:     func.func @matmul_bf16_A_vnni_trans_B_vnni_result_not_written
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

func.func @negative_brgemm_bf16_A_vnni_trans_B_vnni_mixed_acc(%arg0: !memrefA, %arg1: !memrefB,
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



// CHECK-LABEL:     func.func @negative_brgemm_bf16_A_vnni_trans_B_vnni_mixed_acc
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

// A single contraction is not lowered.

!vecA = vector<1x16x2xbf16>
!vecB = vector<1x16x2xbf16>
!vecC = vector<16x16xf32>
!subA = memref<1x16x2xbf16, strided<[32, 2, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d2, d0, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d2, d1, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "reduction", "reduction"],
  kind = #vector.kind<add>
}

func.func @negative_matmul_bf16_A_vnni_trans_B_vnni_single_contract(
    %arg0: memref<64x16x2xbf16>, %arg1: memref<64x16x2xbf16>,
    %arg2: memref<16x16xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %2 = vector.transfer_read %arg2[%c0, %c0], %0 {in_bounds = [true, true]}
      : memref<16x16xf32>, !vecC
  %3 = scf.for %arg3 = %c0 to %c64 step %c1 iter_args(%arg4 = %2) -> (!vecC) {
    %subview = memref.subview %arg0[%arg3, 0, 0] [1, 16, 2] [1, 1, 1]
        : memref<64x16x2xbf16> to !subA
    %subview_0 = memref.subview %arg1[%arg3, 0, 0] [1, 16, 2] [1, 1, 1]
        : memref<64x16x2xbf16> to !subA
    %4 = vector.transfer_read %subview[%c0, %c0, %c0], %1
        {in_bounds = [true, true, true]} : !subA, !vecA
    %5 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
        {in_bounds = [true, true, true]} : !subA, !vecB
    %6 = vector.contract #trait %4, %5, %arg4 : !vecA, !vecB into !vecC
    scf.yield %6 : !vecC
  }
  vector.transfer_write %3, %arg2[%c0, %c0] {in_bounds = [true, true]}
      : !vecC, memref<16x16xf32>
  return
}

// CHECK-LABEL:     func.func @negative_matmul_bf16_A_vnni_trans_B_vnni_single_contract
// CHECK-NOT:       x86.ace
// CHECK:           vector.contract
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

// M and N must be multiples of 32; M = 16 here.

!vecA = vector<1x16x2xbf16>
!vecB = vector<1x16x2xbf16>
!vecC = vector<16x16xf32>
!subA = memref<1x16x2xbf16, strided<[32, 2, 1], offset: ?>>
!subB = memref<1x32x2xbf16, strided<[64, 2, 1], offset: ?>>

#map = affine_map<(d0, d1, d2, d3) -> (d2, d0, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d2, d1, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "reduction", "reduction"],
  kind = #vector.kind<add>
}

func.func @negative_matmul_bf16_A_vnni_trans_B_vnni_m16(
    %arg0: memref<64x16x2xbf16>, %arg1: memref<64x32x2xbf16>,
    %arg2: memref<16x32xf32>) {
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %2 = vector.transfer_read %arg2[%c0, %c0], %0 {in_bounds = [true, true]}
      : memref<16x32xf32>, !vecC
  %3 = vector.transfer_read %arg2[%c0, %c16], %0 {in_bounds = [true, true]}
      : memref<16x32xf32>, !vecC
  %4:2 = scf.for %arg3 = %c0 to %c64 step %c1
      iter_args(%arg4 = %2, %arg5 = %3) -> (!vecC, !vecC) {
    %subview = memref.subview %arg0[%arg3, 0, 0] [1, 16, 2] [1, 1, 1]
        : memref<64x16x2xbf16> to !subA
    %subview_0 = memref.subview %arg1[%arg3, 0, 0] [1, 32, 2] [1, 1, 1]
        : memref<64x32x2xbf16> to !subB
    %5 = vector.transfer_read %subview[%c0, %c0, %c0], %1
        {in_bounds = [true, true, true]} : !subA, !vecA
    %6 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
        {in_bounds = [true, true, true]} : !subB, !vecB
    %7 = vector.transfer_read %subview_0[%c0, %c16, %c0], %1
        {in_bounds = [true, true, true]} : !subB, !vecB
    %8 = vector.contract #trait %5, %6, %arg4 : !vecA, !vecB into !vecC
    %9 = vector.contract #trait %5, %7, %arg5 : !vecA, !vecB into !vecC
    scf.yield %8, %9 : !vecC, !vecC
  }
  vector.transfer_write %4#0, %arg2[%c0, %c0] {in_bounds = [true, true]}
      : !vecC, memref<16x32xf32>
  vector.transfer_write %4#1, %arg2[%c0, %c16] {in_bounds = [true, true]}
      : !vecC, memref<16x32xf32>
  return
}

// CHECK-LABEL:     func.func @negative_matmul_bf16_A_vnni_trans_B_vnni_m16
// CHECK-NOT:       x86.ace
// CHECK-COUNT-2:   vector.contract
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

// A masked accumulator write is kept around the forwarded result.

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

func.func @matmul_bf16_A_vnni_trans_B_vnni_masked_write(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC, %mask: vector<16x16xi1>) {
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
      vector.mask %mask { vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC } : vector<16x16xi1>
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}



// CHECK-LABEL:     func.func @matmul_bf16_A_vnni_trans_B_vnni_masked_write(
// CHECK-SAME:      %[[MASK:[^:]*]]: vector<16x16xi1>
// CHECK-COUNT-4:   x86.ace.tile_mulf
// CHECK:           vector.transfer_read
// CHECK-NEXT:      %[[RES:.+]] = vector.transfer_read
// CHECK:           vector.mask %[[MASK]] { vector.transfer_write %[[RES]], %{{.+}}[%c0, %c16]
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

// Zero-initialized tiles with a masked result write go through the staging
// buffers instead of storing rows into the masked write.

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

func.func @matmul_bf16_A_vnni_trans_B_vnni_zero_acc_masked_write(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC, %mask: vector<16x16xi1>) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c64 = arith.constant 64 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant dense<0.0> : !vecC
  scf.for %arg3 = %c0 to %c128 step %c32 {
    scf.for %arg4 = %c0 to %c128 step %c32 {
      %subview = memref.subview %arg2[%arg3, %arg4] [32, 32] [1, 1]
          : !memrefC to !subC
      %6:4 = scf.for %arg5 = %c0 to %c64 step %c1
          iter_args(%arg6 = %z, %arg7 = %z, %arg8 = %z, %arg9 = %z)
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
      vector.mask %mask { vector.transfer_write %6#1, %subview[%c0, %c16]
          {in_bounds = [true, true]} : !vecC, !subC } : vector<16x16xi1>
      vector.transfer_write %6#0, %subview[%c0, %c0]
          {in_bounds = [true, true]} : !vecC, !subC
    }
  }
  return
}



// CHECK-LABEL:     func.func @matmul_bf16_A_vnni_trans_B_vnni_zero_acc_masked_write(
// CHECK-SAME:      %[[MASK:[^:]*]]: vector<16x16xi1>
// CHECK-COUNT-4:   x86.amx.tile_zero
// CHECK-COUNT-4:   x86.ace.tile_mulf
// CHECK-COUNT-4:   memref.alloca() : memref<16x16xf32>
// CHECK:           vector.transfer_read
// CHECK-NEXT:      %[[RES:.+]] = vector.transfer_read
// CHECK:           vector.mask %[[MASK]] { vector.transfer_write %[[RES]], %{{.+}}[%c0, %c16]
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

// Masked operand reads are not lowered.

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

func.func @negative_matmul_bf16_A_vnni_trans_B_vnni_masked_read(%arg0: !memrefA, %arg1: !memrefB,
    %arg2: !memrefC, %mask: vector<1x16x2xi1>) {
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
        %7 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1, %mask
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



// CHECK-LABEL:     func.func @negative_matmul_bf16_A_vnni_trans_B_vnni_masked_read(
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

// An unrelated global named like a lane-group mask is not reused.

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

memref.global "private" constant @mask_1 : memref<16xi32> = dense<7>

func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_mask_name_clash(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
  return
}

// CHECK-DAG:       memref.global "private" constant @mask_1 : memref<16xi32> = dense<7>
// CHECK-DAG:       memref.global "private" constant @mask_1_0 : memref<16xi32> = dense<[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]>
// CHECK-DAG:       memref.global "private" constant @mask_2 : memref<16xi32>
// CHECK-DAG:       memref.global "private" constant @mask_3 : memref<16xi32>
// CHECK-LABEL:     func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_mask_name_clash
// CHECK:           memref.get_global @mask_1_0
// CHECK:           memref.get_global @mask_2
// CHECK:           memref.get_global @mask_3
// CHECK-COUNT-16:  x86.ace.tile_mulf
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_mask_name_clash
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

// Static subview offsets are kept.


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

func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_static_offsets(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, 0, 0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, 0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, 0, %arg6]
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
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_static_offsets
// CHECK:           vector.load %{{.+}}[%{{.+}}, %c0, %{{.+}}] : memref<32x128x64xi32>, vector<16xi32>
// CHECK-COUNT-16:  x86.ace.tile_mulf
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_static_offsets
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

// The flat B source must have a static shape.


!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x?x128xbf16>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x8x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x8xbf16, strided<[?, 128, 1], offset: ?>>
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

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_dynamic_shape(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_dynamic_shape
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_dynamic_shape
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

// The flat B source must have a static layout.


!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16, strided<[16384, 128, 1], offset: ?>>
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

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_dynamic_layout(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_dynamic_layout
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_dynamic_layout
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

// The A tile of the first tile row must be read at M offset 0.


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

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_swapped_a_tiles(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
          [1, 32, 8] [1, 1, 1] : !memrefB to !subB
      %7 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
          {in_bounds = [true, true, true]} : !subA, !vecA
      %8 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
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
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_swapped_a_tiles
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_swapped_a_tiles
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

// Each accumulator must be read at its tile position in C.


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

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_swapped_acc_tiles(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
        [1, 32, 32] [1, 1, 1] : !memrefC to !subC
    %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %3 = vector.transfer_read %subview[%c0, %c16, %c0], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %4 = vector.transfer_read %subview[%c0, %c0, %c16], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %5 = vector.transfer_read %subview[%c0, %c16, %c16], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %6:4 = scf.for %arg6 = %c0 to %c128 step %c8
        iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5)
        -> (!vecC, !vecC, !vecC, !vecC) {
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_swapped_acc_tiles
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_swapped_acc_tiles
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

// Index computations and chained subviews in the loop bodies are preserved.

!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16>
!memrefC = memref<128x128xf32>
!batchA = memref<1x128x128xbf16, strided<[16384, 128, 1], offset: ?>>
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
#revBatch = affine_map<(d0) -> (31 - d0)>
#revK = affine_map<(d0) -> (120 - d0)>

func.func @brgemm_bf16_A_flat_trans_B_flat_trans_loop_body_ops(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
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
        %batch = affine.apply #revBatch(%arg5)
        %batchA = memref.subview %arg0[%batch, 0, 0] [1, 128, 128] [1, 1, 1]
            : !memrefA to !batchA
        %7:4 = scf.for %arg10 = %c0 to %c128 step %c8
            iter_args(%arg11 = %arg6, %arg12 = %arg7, %arg13 = %arg8,
                      %arg14 = %arg9)
            -> (!vecC, !vecC, !vecC, !vecC) {
          %k = affine.apply #revK(%arg10)
          %subview_0 = memref.subview %batchA[0, %k, %arg3]
              [1, 8, 32] [1, 1, 1] : !batchA to !subA
          %subview_1 = memref.subview %arg1[%batch, %arg4, %k]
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

// CHECK-LABEL:     func.func @brgemm_bf16_A_flat_trans_B_flat_trans_loop_body_ops
// CHECK:           scf.for %[[B:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args
// CHECK:             %[[BATCH:.+]] = affine.apply #{{.+}}(%[[B]])
// CHECK:             %[[BATCH_A:.+]] = memref.subview %arg0[%[[BATCH]], 0, 0]
// CHECK:             scf.for %[[K:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args
// CHECK:               %[[K_OFF:.+]] = affine.apply #{{.+}}(%[[K]])
// CHECK:               memref.subview %[[BATCH_A]][0, %[[K_OFF]], %{{.+}}]
// CHECK:               vector.load %{{.+}}[%[[BATCH]], %{{.+}}, %{{.+}}] : memref<32x128x64xi32>, vector<16xi32>
// CHECK-COUNT-16:      x86.ace.tile_mulf
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @brgemm_bf16_A_flat_trans_B_flat_trans_loop_body_ops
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

// The reduction loop may only carry the accumulators.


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

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_extra_iter_arg(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
        [1, 32, 32] [1, 1, 1] : !memrefC to !subC
    %2 = vector.transfer_read %subview[%c0, %c0, %c0], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %3 = vector.transfer_read %subview[%c0, %c0, %c16], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %4 = vector.transfer_read %subview[%c0, %c16, %c0], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %5 = vector.transfer_read %subview[%c0, %c16, %c16], %0
        {in_bounds = [true, true, true]} : !subC, !vecC
    %6:5 = scf.for %arg6 = %c0 to %c128 step %c8
        iter_args(%arg7 = %2, %arg8 = %3, %arg9 = %4, %arg10 = %5,
                  %count = %c0) -> (!vecC, !vecC, !vecC, !vecC, index) {
      %next = arith.addi %count, %c1 : index
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
      scf.yield %11, %12, %13, %14, %next
          : !vecC, !vecC, !vecC, !vecC, index
    }
    vector.print %6#4 : index
    vector.transfer_write %6#3, %subview[%c0, %c16, %c16]
        {in_bounds = [true, true, true]} : !vecC, !subC
    vector.transfer_write %6#2, %subview[%c0, %c16, %c0]
        {in_bounds = [true, true, true]} : !vecC, !subC
    vector.transfer_write %6#1, %subview[%c0, %c0, %c16]
        {in_bounds = [true, true, true]} : !vecC, !subC
    vector.transfer_write %6#0, %subview[%c0, %c0, %c0]
        {in_bounds = [true, true, true]} : !vecC, !subC
  }
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_extra_iter_arg
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_extra_iter_arg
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

// The i32 view of the flat B source keeps its static layout.


!memrefA = memref<32x128x128xbf16>
!memrefB = memref<32x128x128xbf16, strided<[32768, 256, 1], offset: 64>>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x8x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<1x32x8xbf16, strided<[32768, 256, 1], offset: ?>>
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

func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_static_layout(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_static_layout
// CHECK:           builtin.unrealized_conversion_cast %{{.+}} : !llvm.ptr to memref<32x128x64xi32, strided<[16384, 128, 1], offset: 32>>
// CHECK-COUNT-16:  x86.ace.tile_mulf
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_static_layout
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

// Memory written before the contractions blocks the rewrite.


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

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_write_before_contract(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
          [1, 32, 8] [1, 1, 1] : !memrefB to !subB
      memref.store %1, %arg0[%arg5, %c0, %c0] : !memrefA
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
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_write_before_contract
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_write_before_contract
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

// Memory written after the contractions stays after the outer products.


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

func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_write_after_contract(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%arg5, %c0, %arg6]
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
      memref.store %1, %arg0[%arg5, %c0, %c0] : !memrefA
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
  return
}

// CHECK-LABEL:     func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_write_after_contract
// CHECK:           scf.for
// CHECK:             scf.for
// CHECK-COUNT-16:      x86.ace.tile_mulf
// CHECK:               memref.store
// CHECK-NEXT:          scf.yield
// CHECK-NOT:       vector.contract

// SHUFFLE-LABEL:    func.func @batch_matmul_bf16_A_flat_trans_B_flat_trans_write_after_contract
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

// The VNNI rows of A must be contiguous for the 1-D tile loads.

!memrefA = memref<32x64x128x4xbf16>
!memrefB = memref<32x64x128x2xbf16>
!memrefC = memref<128x128xf32>
!subA = memref<1x1x32x2xbf16, strided<[32768, 512, 4, 1], offset: ?>>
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

func.func @negative_brgemm_bf16_A_vnni_trans_B_vnni_non_contiguous_rows(%arg0: !memrefA, %arg1: !memrefB,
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

// CHECK-LABEL:     func.func @negative_brgemm_bf16_A_vnni_trans_B_vnni_non_contiguous_rows
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_brgemm_bf16_A_vnni_trans_B_vnni_non_contiguous_rows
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

// The subview of the flat B source must keep its two innermost dims.


!memrefA = memref<32x128x128xbf16>
!memrefB = memref<128x32x128xbf16>
!memrefC = memref<32x128x128xf32>
!subA = memref<1x8x32xbf16, strided<[16384, 128, 1], offset: ?>>
!subB = memref<32x8xbf16, strided<[4096, 1], offset: ?>>
!subC = memref<1x32x32xf32, strided<[16384, 128, 1], offset: ?>>
!vecA = vector<1x8x16xbf16>
!vecB = vector<16x8xbf16>
!vecC = vector<1x16x16xf32>

#map = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#trait = {
  indexing_maps = [#map, #map1, #map2],
  iterator_types = ["parallel", "parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_rank_reduced_inner_dim(
    %arg0: !memrefA, %arg1: !memrefB, %arg2: !memrefC) {
  %c16 = arith.constant 16 : index
  %0 = ub.poison : f32
  %1 = ub.poison : bf16
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg2[%arg5, %c0, %c0]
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
      %subview_0 = memref.subview %arg0[%arg5, %arg6, %c0]
          [1, 8, 32] [1, 1, 1] : !memrefA to !subA
      %subview_1 = memref.subview %arg1[%c0, %arg5, %arg6]
          [32, 1, 8] [1, 1, 1] : !memrefB to !subB
      %7 = vector.transfer_read %subview_0[%c0, %c0, %c0], %1
          {in_bounds = [true, true, true]} : !subA, !vecA
      %8 = vector.transfer_read %subview_0[%c0, %c0, %c16], %1
          {in_bounds = [true, true, true]} : !subA, !vecA
      %9 = vector.transfer_read %subview_1[%c0, %c0], %1
          {in_bounds = [true, true]} : !subB, !vecB
      %10 = vector.transfer_read %subview_1[%c16, %c0], %1
          {in_bounds = [true, true]} : !subB, !vecB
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
  return
}

// CHECK-LABEL:     func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_rank_reduced_inner_dim
// CHECK-NOT:       x86.ace
// CHECK-COUNT-4:   vector.contract
// CHECK-NOT:       x86.ace

// SHUFFLE-LABEL:    func.func @negative_batch_matmul_bf16_A_flat_trans_B_flat_trans_rank_reduced_inner_dim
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
