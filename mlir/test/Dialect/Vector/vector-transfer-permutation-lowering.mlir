// RUN: mlir-opt %s --transform-interpreter --split-input-file | FileCheck %s

// TODO: Review the usage of `in_bounds` and remove where not affecting the
// generated output.

///  CHECK: #[[$MAP:.*]] = affine_map<(d0, d1, d2, d3) -> (d1, 0, d3)>

///----------------------------------------------------------------------------------------
/// [Pattern: TransferWritePermutationLowering]
///
/// IN: vector.transfer_write (_transposed_ minor identity permutation map)
/// OUT: vector.transpose + vector.transfer_write (minor identity permutation map)
///----------------------------------------------------------------------------------------

// CHECK-LABEL:   func.func @xfer_write_minor_identity_transposed
// CHECK-SAME:      %[[VEC:.*]]: vector<4x8xi16>,
// CHECK-SAME:      %[[MEM:.*]]: memref<2x2x8x4xi16>
// CHECK:           %[[TR:.*]] = vector.transpose %[[VEC]], [1, 0] : vector<4x8xi16> to vector<8x4xi16>
// CHECK:           vector.transfer_write
// CHECK-NOT:       permutation_map
// CHECK-SAME:      %[[TR]], %[[MEM]]{{.*}} {in_bounds = [true, true]} : vector<8x4xi16>, memref<2x2x8x4xi16>
func.func @xfer_write_minor_identity_transposed(
    %vec: vector<4x8xi16>,
    %mem: memref<2x2x8x4xi16>,
    %idx: index) {

  vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx] {
    in_bounds = [true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (d3, d2)>
  } : vector<4x8xi16>, memref<2x2x8x4xi16>

  return
}

// Even with out-of-bounds accesses, it is safe to apply this pattern

// CHECK-LABEL:   func.func @xfer_write_minor_identity_transposed_out_of_bounds
// CHECK-SAME:      %[[VEC:.*]]: vector<4x8xi16>,
// CHECK-SAME:      %[[MEM:.*]]: memref<2x2x?x?xi16>,
// CHECK-SAME:      %[[IDX:.*]]: index) {
// CHECK:           %[[TR:.*]] = vector.transpose %[[VEC]], [1, 0] : vector<4x8xi16> to vector<8x4xi16>
// Expect the in_bounds attribute to be preserved. Since we don't print it when
// all flags are "false", it should not appear in the output.
// CHECK-NOT:       in_bounds
// CHECK:           vector.transfer_write
// CHECK-NOT:       permutation_map
// CHECK-SAME:      %[[TR]], %[[MEM]][%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]] : vector<8x4xi16>, memref<2x2x?x?xi16>
func.func @xfer_write_minor_identity_transposed_out_of_bounds(
    %vec: vector<4x8xi16>,
    %mem: memref<2x2x?x?xi16>,
    %idx: index) {

  vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx] {
    in_bounds = [false, false],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (d3, d2)>
  } : vector<4x8xi16>, memref<2x2x?x?xi16>

  return
}

// CHECK-LABEL:   func.func @xfer_write_minor_identity_transposed_with_mask_scalable
// CHECK-SAME:      %[[VEC:.*]]: vector<4x[8]xi16>,
// CHECK-SAME:      %[[MEM:.*]]: memref<2x2x?x4xi16>,
// CHECK-SAME:      %[[MASK:.*]]: vector<[8]x4xi1>
// CHECK:           %[[TR:.*]] = vector.transpose %[[VEC]], [1, 0] : vector<4x[8]xi16> to vector<[8]x4xi16>
// CHECK:           vector.transfer_write
// CHECK-NOT:       permutation_map
// CHECK-SAME:      %[[TR]], %[[MEM]]{{.*}}, %[[MASK]] {in_bounds = [true, true]} : vector<[8]x4xi16>, memref<2x2x?x4xi16>
func.func @xfer_write_minor_identity_transposed_with_mask_scalable(
    %vec: vector<4x[8]xi16>,
    %mem: memref<2x2x?x4xi16>,
    %mask: vector<[8]x4xi1>,
    %idx: index) {

  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx], %mask {
    in_bounds = [true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (d3, d2)>
  } : vector<4x[8]xi16>, memref<2x2x?x4xi16>

  return
}

// CHECK-LABEL:   func.func @xfer_write_minor_identity_transposed_map_masked
// CHECK-SAME:      %[[VEC:.*]]: vector<4x8xi16>,
// CHECK-SAME:      %[[MEM:.*]]: memref<2x2x8x4xi16>,
// CHECK-SAME:      %[[MASK:.*]]: vector<8x4xi1>
// CHECK:           %[[TR:.*]] = vector.transpose %[[VEC]], [1, 0] : vector<4x8xi16> to vector<8x4xi16>
// CHECK:           vector.mask %[[MASK]] { vector.transfer_write %[[TR]], %[[MEM]]{{.*}} {in_bounds = [true, true]} : vector<8x4xi16>, memref<2x2x8x4xi16> } : vector<8x4xi1>
func.func @xfer_write_minor_identity_transposed_map_masked(
    %vec: vector<4x8xi16>,
    %mem: memref<2x2x8x4xi16>,
    %mask: vector<8x4xi1>,
    %idx: index) {

  %c0 = arith.constant 0 : index
  vector.mask %mask {
    vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx] {
      in_bounds = [true, true],
      permutation_map = affine_map<(d0, d1, d2, d3) -> (d3, d2)>
    } : vector<4x8xi16>, memref<2x2x8x4xi16>
  } : vector<8x4xi1>

  return
}

///----------------------------------------------------------------------------------------
/// [Patterns: TransferWriteNonPermutationLowering + TransferWritePermutationLowering]
///
/// IN: vector.transfer_write
///         (neither a minor identity nor transposed minor identity map)
/// OUT 1: vector.broadcast + vector.transfer_write
///         (transposed minor identity)
/// OUT 2: vector.transfer_write -> vector.broadcast + vector.transpose
///        + vector.transfer_write (minor identity)
///----------------------------------------------------------------------------------------

// CHECK-LABEL:   func.func @xfer_write_non_minor_identity(
// CHECK-SAME:      %[[MEM:.*]]: memref<?x?xf32>,
// CHECK-SAME:      %[[VEC:.*]]: vector<7xf32>,
// CHECK-SAME:      %[[IDX_1:.*]]: index, %[[IDX_2:.*]]: index) {
// CHECK:           %[[BC:.*]] = vector.broadcast %[[VEC]] : vector<7xf32> to vector<1x7xf32>
// CHECK:           %[[TR:.*]] = vector.transpose %[[BC]], [1, 0] : vector<1x7xf32> to vector<7x1xf32>
// CHECK:           vector.transfer_write %[[TR]], %[[MEM]]{{\[}}%[[IDX_1]], %[[IDX_2]]] {in_bounds = [false, true]} : vector<7x1xf32>, memref<?x?xf32>
func.func @xfer_write_non_minor_identity(
    %mem : memref<?x?xf32>,
    %vec : vector<7xf32>,
    %idx_1 : index,
    %idx_2 : index) {

  vector.transfer_write %vec, %mem[%idx_1, %idx_2] {
    permutation_map = affine_map<(d0, d1) -> (d0)>
  } : vector<7xf32>, memref<?x?xf32>

  return
}

// Even with out-of-bounds accesses, it is safe to apply this pattern

// CHECK-LABEL:   func.func @xfer_write_non_minor_identity_with_mask_out_of_bounds(
// CHECK-SAME:      %[[MEM:.*]]: memref<?x?xf32>,
// CHECK-SAME:      %[[VEC:.*]]: vector<7xf32>,
// CHECK-SAME:      %[[IDX_1:.*]]: index, %[[IDX_2:.*]]: index,
// CHECK-SAME:      %[[MASK:.*]]: vector<7xi1>) {
// CHECK:           %[[BC_VEC:.*]] = vector.broadcast %[[VEC]] : vector<7xf32> to vector<1x7xf32>
// CHECK:           %[[BC_MASK:.*]] = vector.broadcast %[[MASK]] : vector<7xi1> to vector<1x7xi1>
// CHECK:           %[[TR_MASK:.*]] = vector.transpose %[[BC_MASK]], [1, 0] : vector<1x7xi1> to vector<7x1xi1>
// CHECK:           %[[TR_VEC:.*]] = vector.transpose %[[BC_VEC]], [1, 0] : vector<1x7xf32> to vector<7x1xf32>
// CHECK:           vector.transfer_write %[[TR_VEC]], %[[MEM]]{{\[}}%[[IDX_1]], %[[IDX_2]]], %[[TR_MASK]] {in_bounds = [false, true]} : vector<7x1xf32>, memref<?x?xf32>
func.func @xfer_write_non_minor_identity_with_mask_out_of_bounds(
    %mem : memref<?x?xf32>,
    %vec : vector<7xf32>,
    %idx_1 : index,
    %idx_2 : index,
    %mask : vector<7xi1>) {

  vector.transfer_write %vec, %mem[%idx_1, %idx_2], %mask {
    permutation_map = affine_map<(d0, d1) -> (d0)>,
    in_bounds = [false]
  } : vector<7xf32>, memref<?x?xf32>

  return
}

// The missing dim (d2) is between the dims that are written to, so the mask
// gets its unit dim in the middle as well.

// CHECK-LABEL:   func.func @xfer_write_non_minor_identity_with_mask_missing_inner_dim(
// CHECK-SAME:      %[[MEM:.*]]: memref<?x?x?x?xf32>,
// CHECK-SAME:      %[[VEC:.*]]: vector<7x8xf32>,
// CHECK-SAME:      %[[MASK:.*]]: vector<7x8xi1>,
// CHECK-SAME:      %[[IDX:.*]]: index) {
// CHECK:           %[[BC_VEC:.*]] = vector.broadcast %[[VEC]] : vector<7x8xf32> to vector<1x7x8xf32>
// CHECK:           %[[BC_MASK:.*]] = vector.broadcast %[[MASK]] : vector<7x8xi1> to vector<1x7x8xi1>
// CHECK:           %[[TR_MASK:.*]] = vector.transpose %[[BC_MASK]], [1, 0, 2] : vector<1x7x8xi1> to vector<7x1x8xi1>
// CHECK:           %[[TR_VEC:.*]] = vector.transpose %[[BC_VEC]], [1, 0, 2] : vector<1x7x8xf32> to vector<7x1x8xf32>
// CHECK:           vector.transfer_write %[[TR_VEC]], %[[MEM]]{{\[}}%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]], %[[TR_MASK]] {in_bounds = [false, true, false]} : vector<7x1x8xf32>, memref<?x?x?x?xf32>
func.func @xfer_write_non_minor_identity_with_mask_missing_inner_dim(
    %mem : memref<?x?x?x?xf32>,
    %vec : vector<7x8xf32>,
    %mask : vector<7x8xi1>,
    %idx : index) {

  vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx], %mask {
    permutation_map = affine_map<(d0, d1, d2, d3) -> (d1, d3)>
  } : vector<7x8xf32>, memref<?x?x?x?xf32>

  return
}

// Two missing dims (d1 and d3) that are not next to each other.

// CHECK-LABEL:   func.func @xfer_write_non_minor_identity_with_mask_two_missing_inner_dims(
// CHECK-SAME:      %[[MEM:.*]]: memref<?x?x?x?x?xf32>,
// CHECK-SAME:      %[[VEC:.*]]: vector<6x7x8xf32>,
// CHECK-SAME:      %[[MASK:.*]]: vector<6x7x8xi1>,
// CHECK-SAME:      %[[IDX:.*]]: index) {
// CHECK:           %[[BC_VEC:.*]] = vector.broadcast %[[VEC]] : vector<6x7x8xf32> to vector<1x1x6x7x8xf32>
// CHECK:           %[[BC_MASK:.*]] = vector.broadcast %[[MASK]] : vector<6x7x8xi1> to vector<1x1x6x7x8xi1>
// CHECK:           %[[TR_MASK:.*]] = vector.transpose %[[BC_MASK]], [2, 0, 3, 1, 4] : vector<1x1x6x7x8xi1> to vector<6x1x7x1x8xi1>
// CHECK:           %[[TR_VEC:.*]] = vector.transpose %[[BC_VEC]], [2, 0, 3, 1, 4] : vector<1x1x6x7x8xf32> to vector<6x1x7x1x8xf32>
// CHECK:           vector.transfer_write %[[TR_VEC]], %[[MEM]]{{\[}}%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]], %[[TR_MASK]] {in_bounds = [false, true, false, true, false]} : vector<6x1x7x1x8xf32>, memref<?x?x?x?x?xf32>
func.func @xfer_write_non_minor_identity_with_mask_two_missing_inner_dims(
    %mem : memref<?x?x?x?x?xf32>,
    %vec : vector<6x7x8xf32>,
    %mask : vector<6x7x8xi1>,
    %idx : index) {

  vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx, %idx], %mask {
    permutation_map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4)>
  } : vector<6x7x8xf32>, memref<?x?x?x?x?xf32>

  return
}

// CHECK-LABEL:     func.func @xfer_write_non_minor_identity_with_mask_scalable(
// CHECK-SAME:        %[[VEC:.*]]: vector<4x[8]xi16>,
// CHECK-SAME:        %[[MEM:.*]]: memref<1x4x?x1xi16>,
// CHECK-SAME:        %[[MASK:.*]]: vector<4x[8]xi1>
// CHECK:             %[[BC_1:.*]] = vector.broadcast %[[VEC]] : vector<4x[8]xi16> to vector<1x4x[8]xi16>
// CHECK:             %[[BC_2:.*]] = vector.broadcast %[[MASK]] : vector<4x[8]xi1> to vector<1x4x[8]xi1>
// CHECK:             %[[TRANSPOSE_1:.*]] =  vector.transpose %[[BC_2]], [1, 2, 0] : vector<1x4x[8]xi1> to vector<4x[8]x1xi1>
// CHECK:             %[[TRANSPOSE_2:.*]] =  vector.transpose %[[BC_1]], [1, 2, 0] : vector<1x4x[8]xi16> to vector<4x[8]x1xi16>
// CHECK:             vector.transfer_write %[[TRANSPOSE_2]], %[[MEM]]{{.*}}, %[[TRANSPOSE_1]] {in_bounds = [true, true, true]} : vector<4x[8]x1xi16>, memref<1x4x?x1xi16>
func.func @xfer_write_non_minor_identity_with_mask_scalable(
    %vec: vector<4x[8]xi16>,
    %mem: memref<1x4x?x1xi16>,
    %mask: vector<4x[8]xi1>,
    %idx: index){

  vector.transfer_write %vec, %mem[%idx, %idx, %idx, %idx], %mask {
    in_bounds = [true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
  } : vector<4x[8]xi16>, memref<1x4x?x1xi16>

  return
}

// The mask of vector.mask gets the same unit dims as the vector.

// CHECK-LABEL: func @xfer_write_non_minor_identity_masked
//  CHECK-SAME:   %[[DEST:.*]]: tensor<?x?xf32>,
//  CHECK-SAME:   %[[VEC:.*]]: vector<16xf32>,
//  CHECK-SAME:   %[[IDX:.*]]: index,
//  CHECK-SAME:   %[[MASK:.*]]: vector<16xi1>
//       CHECK:   %[[BC_VEC:.*]] = vector.broadcast %[[VEC]] : vector<16xf32> to vector<1x16xf32>
//       CHECK:   %[[BC_MASK:.*]] = vector.broadcast %[[MASK]] : vector<16xi1> to vector<1x16xi1>
//       CHECK:   %[[TR_MASK:.*]] = vector.transpose %[[BC_MASK]], [1, 0] : vector<1x16xi1> to vector<16x1xi1>
//       CHECK:   %[[TR_VEC:.*]] = vector.transpose %[[BC_VEC]], [1, 0] : vector<1x16xf32> to vector<16x1xf32>
//       CHECK:   vector.mask %[[TR_MASK]] { vector.transfer_write %[[TR_VEC]], %[[DEST]]{{.*}} : vector<16x1xf32>, tensor<?x?xf32> } : vector<16x1xi1> -> tensor<?x?xf32>
func.func @xfer_write_non_minor_identity_masked(
    %dest: tensor<?x?xf32>,
    %vec: vector<16xf32>,
    %idx: index,
    %mask: vector<16xi1>) -> tensor<?x?xf32> {

  %res = vector.mask %mask {
    vector.transfer_write %vec, %dest[%idx, %idx] {
      permutation_map = affine_map<(d0, d1) -> (d0)>
    } : vector<16xf32>, tensor<?x?xf32>
  } : vector<16xi1> -> tensor<?x?xf32>

  return %res : tensor<?x?xf32>
}

// CHECK-LABEL: func.func @xfer_write_non_minor_identity_masked_scalable
//  CHECK-SAME:   %[[VEC:.*]]: vector<4x[8]xi16>,
//  CHECK-SAME:   %[[DEST:.*]]: tensor<?x?x?x?xi16>,
//  CHECK-SAME:   %[[MASK:.*]]: vector<4x[8]xi1>
//  CHECK-SAME:   -> tensor<?x?x?x?xi16> {
//       CHECK:   %[[BC_VEC:.*]] = vector.broadcast %[[VEC]] : vector<4x[8]xi16> to vector<1x4x[8]xi16>
//       CHECK:   %[[BC_MASK:.*]] = vector.broadcast %[[MASK]] : vector<4x[8]xi1> to vector<1x4x[8]xi1>
//       CHECK:   %[[TR_MASK:.*]] = vector.transpose %[[BC_MASK]], [1, 2, 0] : vector<1x4x[8]xi1> to vector<4x[8]x1xi1>
//       CHECK:   %[[TR_VEC:.*]] = vector.transpose %[[BC_VEC]], [1, 2, 0] : vector<1x4x[8]xi16> to vector<4x[8]x1xi16>
//       CHECK:   vector.mask %[[TR_MASK]] { vector.transfer_write %[[TR_VEC]], %[[DEST]]{{.*}} : vector<4x[8]x1xi16>, tensor<?x?x?x?xi16> } : vector<4x[8]x1xi1> -> tensor<?x?x?x?xi16>
func.func @xfer_write_non_minor_identity_masked_scalable(
    %vec: vector<4x[8]xi16>,
    %dest: tensor<?x?x?x?xi16>,
    %mask:  vector<4x[8]xi1>,
    %idx: index) -> tensor<?x?x?x?xi16> {

  %c0 = arith.constant 0 : index
  %res = vector.mask %mask {
    vector.transfer_write %vec, %dest[%idx, %idx, %idx, %idx] {
      in_bounds = [true, true],
      permutation_map = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
    } : vector<4x[8]xi16>, tensor<?x?x?x?xi16>
  } : vector<4x[8]xi1> -> tensor<?x?x?x?xi16>

  return %res : tensor<?x?x?x?xi16>
}

// The missing dim (d2) is between the dims that are written to, so the mask
// gets its unit dim in the middle as well.

// CHECK-LABEL: func @xfer_write_non_minor_identity_masked_2
//  CHECK-SAME:   %[[DEST:.*]]: tensor<?x?x?x?xf32>
//  CHECK-SAME:   %[[VEC:.*]]: vector<14x8x16xf32>
//  CHECK-SAME:   %[[MASK:.*]]: vector<14x8x16xi1>
//  CHECK-SAME:   %[[DIM:.*]]: index
//       CHECK:   %[[BC_VEC:.*]] = vector.broadcast %[[VEC]] : vector<14x8x16xf32> to vector<1x14x8x16xf32>
//       CHECK:   %[[BC_MASK:.*]] = vector.broadcast %[[MASK]] : vector<14x8x16xi1> to vector<1x14x8x16xi1>
//       CHECK:   %[[TR_MASK:.*]] = vector.transpose %[[BC_MASK]], [1, 2, 0, 3] : vector<1x14x8x16xi1> to vector<14x8x1x16xi1>
//       CHECK:   %[[TR_VEC:.*]] = vector.transpose %[[BC_VEC]], [1, 2, 0, 3] : vector<1x14x8x16xf32> to vector<14x8x1x16xf32>
//       CHECK:   vector.mask %[[TR_MASK]] { vector.transfer_write %[[TR_VEC]], %[[DEST]]{{.*}} {in_bounds = [false, false, true, true]} : vector<14x8x1x16xf32>, tensor<?x?x?x?xf32> } : vector<14x8x1x16xi1> -> tensor<?x?x?x?xf32>
func.func @xfer_write_non_minor_identity_masked_2(
    %dest : tensor<?x?x?x?xf32>,
    %vec : vector<14x8x16xf32>,
    %mask:  vector<14x8x16xi1>,
    %idx: index) -> tensor<?x?x?x?xf32> {

  %res = vector.mask %mask {
    vector.transfer_write %vec, %dest[%idx, %idx, %idx, %idx] {
      in_bounds = [false, false, true],
      permutation_map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
    } : vector<14x8x16xf32>, tensor<?x?x?x?xf32>
  } : vector<14x8x16xi1> -> tensor<?x?x?x?xf32>

  return %res : tensor<?x?x?x?xf32>
}

///----------------------------------------------------------------------------------------
/// [Pattern: TransferOpReduceRank (for leading 0 dim) + 
///           TransferReadPermutationLowering (for transposed minor identity)]
///
/// IN: vector.transfer_read
///     (_transposed_ minor identity permutation map, with 0 or more broadcast dims)
/// OUT: vector.transfer_read + vector.broadcast + vector.transpose
///     (minor identity permutation map with 0 or more leading broadcast dims)
///----------------------------------------------------------------------------------------
/// TODO: Inner broadcast dim - see also the block at the bottom of this file

// CHECK-LABEL:   func.func @xfer_read_minor_identity_transposed_with_mask
// CHECK-SAME:      %[[MEM:.*]]: memref<?x?xf32>,
// CHECK-SAME:      %[[MASK:.*]]: vector<2x4xi1>
// CHECK-SAME:      %[[IDX:.*]]: index
// CHECK:           %[[PASS_THROUGH:.*]] = arith.constant 0.000000e+00 : f32
// CHECK:           %[[T_READ:.*]] = vector.transfer_read %[[MEM]]{{\[}}%[[IDX]], %[[IDX]]], %[[PASS_THROUGH]], %[[MASK]] {in_bounds = [true, true]} : memref<?x?xf32>, vector<2x4xf32>
// CHECK:           %[[BCAST:.*]] = vector.broadcast %[[T_READ]] : vector<2x4xf32> to vector<8x2x4xf32>
// CHECK:           %[[TRANSPOSE:.*]] = vector.transpose %[[BCAST]], [0, 2, 1] : vector<8x2x4xf32> to vector<8x4x2xf32>
// CHECK:           return %[[TRANSPOSE]] : vector<8x4x2xf32>
func.func @xfer_read_minor_identity_transposed_with_mask(
    %mem: memref<?x?xf32>,
    %mask: vector<2x4xi1>,
    %idx: index) -> (vector<8x4x2xf32>) {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.transfer_read %mem[%idx, %idx], %pad, %mask {
    in_bounds = [true, true, true],
    permutation_map = affine_map<(d0, d1) -> (0, d1, d0)>
  } : memref<?x?xf32>, vector<8x4x2xf32>

  return %res : vector<8x4x2xf32>
}

// CHECK-LABEL:   func.func @xfer_read_minor_identity_transposed_with_mask_scalable(
// CHECK-SAME:      %[[MEM:.*]]: memref<?x?xf32>,
// CHECK-SAME:      %[[MASK:.*]]: vector<2x[4]xi1>
// CHECK-SAME:      %[[IDX:.*]]: index
// CHECK:           %[[PAD:.*]] = arith.constant 0.000000e+00 : f32
// CHECK:           %[[T_READ:.*]] = vector.transfer_read %[[MEM]]{{\[}}%[[IDX]], %[[IDX]]], %[[PAD]], %[[MASK]] {in_bounds = [true, true]} : memref<?x?xf32>, vector<2x[4]xf32>
// CHECK:           %[[BCAST:.*]] = vector.broadcast %[[T_READ]] : vector<2x[4]xf32> to vector<8x2x[4]xf32>
// CHECK:           %[[TRANSPOSE:.*]] = vector.transpose %[[BCAST]], [0, 2, 1] : vector<8x2x[4]xf32> to vector<8x[4]x2xf32>
// CHECK:           return %[[TRANSPOSE]] : vector<8x[4]x2xf32>
func.func @xfer_read_minor_identity_transposed_with_mask_scalable(
    %mem: memref<?x?xf32>,
    %mask: vector<2x[4]xi1>,
    %idx: index) -> (vector<8x[4]x2xf32>) {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.transfer_read %mem[%idx, %idx], %pad, %mask {
    in_bounds = [true, true, true],
    permutation_map = affine_map<(d0, d1) -> (0, d1, d0)>
  } : memref<?x?xf32>, vector<8x[4]x2xf32>

  return %res : vector<8x[4]x2xf32>
}

// CHECK-LABEL: func @xfer_read_minor_identity_transposed_masked(
//  CHECK-SAME:   %[[DEST:.*]]: tensor<?x?xf32>,
//  CHECK-SAME:   %[[MASK:.*]]: vector<2x4xi1>
//  CHECK-SAME:   %[[IDX:.*]]: index
//       CHECK:   %[[T_READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[DEST]]{{.*}}: tensor<?x?xf32>, vector<2x4xf32> } : vector<2x4xi1> -> vector<2x4xf32>
//       CHECK:   %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<2x4xf32> to vector<8x2x4xf32>
//       CHECK:   vector.transpose %[[BC]], [0, 2, 1] : vector<8x2x4xf32> to vector<8x4x2xf32>
func.func @xfer_read_minor_identity_transposed_masked(
    %dest: tensor<?x?xf32>,
    %mask: vector<2x4xi1>,
    %idx: index) -> (vector<8x4x2xf32>) {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.mask %mask {
    vector.transfer_read %dest[%idx, %idx], %pad {
    in_bounds = [true, true, true],
    permutation_map = affine_map<(d0, d1) -> (0, d1, d0)>
    } : tensor<?x?xf32>, vector<8x4x2xf32>
  } : vector<2x4xi1> -> vector<8x4x2xf32>

  return %res : vector<8x4x2xf32>
}

// CHECK-LABEL:  func.func @xfer_read_minor_identity_transposed_masked_scalable(
//  CHECK-SAME:    %[[DEST:.*]]: tensor<?x?xf32>,
//  CHECK-SAME:    %[[MASK:.*]]: vector<2x[4]xi1>
//       CHECK:    %[[T_READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[DEST]]{{.*}} : tensor<?x?xf32>, vector<2x[4]xf32> } : vector<2x[4]xi1> -> vector<2x[4]xf32>
//       CHECK:    %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<2x[4]xf32> to vector<8x2x[4]xf32>
//       CHECK:    vector.transpose %[[BC]], [0, 2, 1] : vector<8x2x[4]xf32> to vector<8x[4]x2xf32>
func.func @xfer_read_minor_identity_transposed_masked_scalable(
  %dest: tensor<?x?xf32>,
  %mask: vector<2x[4]xi1>,
  %idx: index) -> vector<8x[4]x2xf32> {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.mask %mask {
    vector.transfer_read %dest[%idx, %idx], %pad {
      in_bounds = [true, true, true],
      permutation_map = affine_map<(d0, d1) -> (0, d1, d0)>
    } : tensor<?x?xf32>, vector<8x[4]x2xf32>
  } :vector<2x[4]xi1> -> vector<8x[4]x2xf32>

  return %res : vector<8x[4]x2xf32>
}

// The permutation is a rotation rather than a swap, so the passthru transpose
// is not its own inverse.
// CHECK-LABEL: func @xfer_read_minor_identity_transposed_masked_with_passthru(
//  CHECK-SAME:   %[[DEST:.*]]: tensor<?x?x?xf32>,
//  CHECK-SAME:   %[[MASK:.*]]: vector<3x4x2xi1>,
//  CHECK-SAME:   %[[PASSTHRU:.*]]: vector<2x3x4xf32>,
//  CHECK-SAME:   %[[IDX:.*]]: index
//       CHECK:   %[[PT:.*]] = vector.transpose %[[PASSTHRU]], [1, 2, 0] : vector<2x3x4xf32> to vector<3x4x2xf32>
//       CHECK:   %[[T_READ:.*]] = vector.mask %[[MASK]], %[[PT]] { vector.transfer_read %[[DEST]]{{.*}} : tensor<?x?x?xf32>, vector<3x4x2xf32> } : vector<3x4x2xi1> -> vector<3x4x2xf32>
//       CHECK:   vector.transpose %[[T_READ]], [2, 0, 1] : vector<3x4x2xf32> to vector<2x3x4xf32>
func.func @xfer_read_minor_identity_transposed_masked_with_passthru(
    %dest: tensor<?x?x?xf32>,
    %mask: vector<3x4x2xi1>,
    %passthru: vector<2x3x4xf32>,
    %idx: index) -> (vector<2x3x4xf32>) {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.mask %mask, %passthru {
    vector.transfer_read %dest[%idx, %idx, %idx], %pad {
      in_bounds = [true, true, true],
      permutation_map = affine_map<(d0, d1, d2) -> (d2, d0, d1)>
    } : tensor<?x?x?xf32>, vector<2x3x4xf32>
  } : vector<3x4x2xi1> -> vector<2x3x4xf32>

  return %res : vector<2x3x4xf32>
}

///----------------------------------------------------------------------------------------
/// [Pattern: TransferOpReduceRank]
///
/// IN: vector.transfer_read (minor identity map + broadcast)
/// OUT: vector.transfer_read + vector.broadcast
///----------------------------------------------------------------------------------------

// CHECK-LABEL:   func.func @xfer_read_minor_identitiy_bcast_dims
//  CHECK-SAME:     %[[MEM:.*]]: memref<?x?x?x?xf32>, %[[IDX:.*]]: index) -> vector<8x4x2x3xf32> {
//       CHECK:     %[[T_READ:.*]] = vector.transfer_read %[[MEM]][%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]]{{.*}} permutation_map = #[[$MAP]]} : memref<?x?x?x?xf32>, vector<4x2x3xf32>
//       CHECK:     %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<4x2x3xf32> to vector<8x4x2x3xf32>
//       CHECK:     return %[[BC]] : vector<8x4x2x3xf32>
func.func @xfer_read_minor_identitiy_bcast_dims(
    %mem: memref<?x?x?x?xf32>,
    %idx: index) -> vector<8x4x2x3xf32> {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.transfer_read %mem[%idx, %idx, %idx, %idx], %pad {
    in_bounds = [true, true, true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (0, d1, 0, d3)>
  } : memref<?x?x?x?xf32>, vector<8x4x2x3xf32>

  return %res : vector<8x4x2x3xf32>
}

// CHECK-LABEL:   func.func @xfer_read_minor_identitiy_bcast_dims_scalable
//  CHECK-SAME:     %[[MEM:.*]]: memref<?x?x?x?xf32>, %[[IDX:.*]]: index) -> vector<8x[4]x2x3xf32> {
//       CHECK:     %[[T_READ:.*]] = vector.transfer_read %[[MEM]][%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]]{{.*}} permutation_map = #[[$MAP]]} : memref<?x?x?x?xf32>, vector<[4]x2x3xf32>
//       CHECK:     %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<[4]x2x3xf32> to vector<8x[4]x2x3xf32>
//       CHECK:     return %[[BC]] : vector<8x[4]x2x3xf32>
func.func @xfer_read_minor_identitiy_bcast_dims_scalable(
    %mem: memref<?x?x?x?xf32>,
    %idx: index) -> vector<8x[4]x2x3xf32> {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.transfer_read %mem[%idx, %idx, %idx, %idx], %pad {
    in_bounds = [true, true, true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (0, d1, 0, d3)>
  } : memref<?x?x?x?xf32>, vector<8x[4]x2x3xf32>

  return %res : vector<8x[4]x2x3xf32>
}

// CHECK-LABEL:   func.func @xfer_read_minor_identitiy_bcast_dims_with_mask
//  CHECK-SAME:     %[[MEM:.*]]: memref<?x?x?x?xf32>
//  CHECK-SAME:     %[[MASK:.*]]: vector<4x3xi1>
//  CHECK-SAME:     %[[IDX:.*]]: index) -> vector<8x4x2x3xf32>
//       CHECK:     %[[PASS_THROUGH:.*]] = arith.constant 0.000000e+00 : f32
//       CHECK:     %[[T_READ:.*]] = vector.transfer_read %[[MEM]][%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]], %[[PASS_THROUGH]], %[[MASK]]{{.*}} permutation_map = #[[$MAP]]} : memref<?x?x?x?xf32>, vector<4x2x3xf32>
//       CHECK:     %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<4x2x3xf32> to vector<8x4x2x3xf32>
//       CHECK:     return %[[BC]] : vector<8x4x2x3xf32>
func.func @xfer_read_minor_identitiy_bcast_dims_with_mask(
    %mem: memref<?x?x?x?xf32>,
    %mask: vector<4x3xi1>,
    %idx: index) -> vector<8x4x2x3xf32> {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.transfer_read %mem[%idx, %idx, %idx, %idx], %pad, %mask {
    in_bounds = [true, true, true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (0, d1, 0, d3)>
  } : memref<?x?x?x?xf32>, vector<8x4x2x3xf32>

  return %res : vector<8x4x2x3xf32>
}

// CHECK-LABEL:   func.func @xfer_read_minor_identitiy_bcast_dims_with_mask_scalable
//  CHECK-SAME:     %[[MEM:.*]]: memref<?x?x?x?xf32>
//  CHECK-SAME:     %[[MASK:.*]]: vector<[4]x3xi1>
//  CHECK-SAME:     %[[IDX:.*]]: index) -> vector<8x[4]x2x3xf32>
//       CHECK:     %[[PASS_THROUGH:.*]] = arith.constant 0.000000e+00 : f32
//       CHECK:     %[[T_READ:.*]] = vector.transfer_read %[[MEM]][%[[IDX]], %[[IDX]], %[[IDX]], %[[IDX]]], %[[PASS_THROUGH]], %[[MASK]]{{.*}} permutation_map = #[[$MAP]]} : memref<?x?x?x?xf32>, vector<[4]x2x3xf32>
//       CHECK:     %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<[4]x2x3xf32> to vector<8x[4]x2x3xf32>
//       CHECK:     return %[[BC]] : vector<8x[4]x2x3xf32>
func.func @xfer_read_minor_identitiy_bcast_dims_with_mask_scalable(
    %mem: memref<?x?x?x?xf32>,
    %mask: vector<[4]x3xi1>,
    %idx: index) -> vector<8x[4]x2x3xf32> {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.transfer_read %mem[%idx, %idx, %idx, %idx], %pad, %mask {
    in_bounds = [true, true, true, true],
    permutation_map = affine_map<(d0, d1, d2, d3) -> (0, d1, 0, d3)>
  } : memref<?x?x?x?xf32>, vector<8x[4]x2x3xf32>

  return %res : vector<8x[4]x2x3xf32>
}

// The mask has no dim for the broadcast dims,so the lower-rank read keeps it.

// CHECK-LABEL:   func.func @xfer_read_minor_identitiy_bcast_dims_masked
//  CHECK-SAME:     %[[MEM:.*]]: memref<?x?x?x?xf32>,
//  CHECK-SAME:     %[[MASK:.*]]: vector<4x3xi1>
//  CHECK-SAME:     %[[IDX:.*]]: index) -> vector<8x4x2x3xf32> {
//       CHECK:     %[[T_READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[MEM]]{{.*}} permutation_map = #[[$MAP]]} : memref<?x?x?x?xf32>, vector<4x2x3xf32> } : vector<4x3xi1> -> vector<4x2x3xf32>
//       CHECK:     %[[BC:.*]] = vector.broadcast %[[T_READ]] : vector<4x2x3xf32> to vector<8x4x2x3xf32>
//       CHECK:     return %[[BC]] : vector<8x4x2x3xf32>
func.func @xfer_read_minor_identitiy_bcast_dims_masked(
    %mem: memref<?x?x?x?xf32>,
    %mask: vector<4x3xi1>,
    %idx: index) -> vector<8x4x2x3xf32> {

  %pad = arith.constant 0.000000e+00 : f32

  %res = vector.mask %mask {
    vector.transfer_read %mem[%idx, %idx, %idx, %idx], %pad {
      in_bounds = [true, true, true, true],
      permutation_map = affine_map<(d0, d1, d2, d3) -> (0, d1, 0, d3)>
    } : memref<?x?x?x?xf32>, vector<8x4x2x3xf32>
  } : vector<4x3xi1> -> vector<8x4x2x3xf32>

  return %res : vector<8x4x2x3xf32>
}

// The passthru, due to the permutation_map, has the leading broadcast dim, 
// so the read is not reduced.

// CHECK-LABEL:   func.func @negative_xfer_read_bcast_dim_masked_with_passthru
//   CHECK-NOT:     vector.broadcast
//       CHECK:     vector.mask %{{.*}}, %{{.*}} { vector.transfer_read {{.*}} : memref<?x?xf32>, vector<2x4xf32> } : vector<4xi1> -> vector<2x4xf32>
func.func @negative_xfer_read_bcast_dim_masked_with_passthru(
    %mem: memref<?x?xf32>, %mask: vector<4xi1>, %passthru: vector<2x4xf32>,
    %idx: index) -> vector<2x4xf32> {
  %pad = arith.constant 0.0 : f32
  %res = vector.mask %mask, %passthru {
    vector.transfer_read %mem[%idx, %idx], %pad {
      permutation_map = affine_map<(d0, d1) -> (0, d1)>
    } : memref<?x?xf32>, vector<2x4xf32>
  } : vector<4xi1> -> vector<2x4xf32>
  return %res : vector<2x4xf32>
}

///----------------------------------------------------------------------------------------
/// [Pattern: all of the above]
///
/// A source with a vector element type is not supported: the vector has more
/// dims than the permutation map has results. The transfer is not lowered.
///----------------------------------------------------------------------------------------

// CHECK-LABEL:   func.func @negative_xfer_read_permutation_vector_element
//       CHECK:     vector.transfer_read {{.*}}permutation_map{{.*}} : memref<2x2xvector<2xi8>>, vector<2x2x2xi8>
//  CHECK-NEXT:     return
func.func @negative_xfer_read_permutation_vector_element(
    %mem: memref<2x2xvector<2xi8>>, %pad: vector<2xi8>, %idx: index) -> vector<2x2x2xi8> {
  %res = vector.transfer_read %mem[%idx, %idx], %pad {
    permutation_map = affine_map<(d0, d1) -> (d1, d0)>
  } : memref<2x2xvector<2xi8>>, vector<2x2x2xi8>
  return %res : vector<2x2x2xi8>
}

// CHECK-LABEL:   func.func @negative_xfer_write_permutation_vector_element
//   CHECK-NOT:     vector.transpose
//       CHECK:     vector.transfer_write {{.*}}permutation_map{{.*}} : vector<2x2x2xi8>, memref<2x2xvector<2xi8>>
func.func @negative_xfer_write_permutation_vector_element(
    %vec: vector<2x2x2xi8>, %mem: memref<2x2xvector<2xi8>>, %idx: index) {
  vector.transfer_write %vec, %mem[%idx, %idx] {
    permutation_map = affine_map<(d0, d1) -> (d1, d0)>
  } : vector<2x2x2xi8>, memref<2x2xvector<2xi8>>
  return
}

// CHECK-LABEL:   func.func @negative_xfer_write_non_permutation_vector_element
//   CHECK-NOT:     vector.broadcast
//       CHECK:     vector.transfer_write {{.*}}permutation_map{{.*}} : vector<2x2xi8>, memref<2x2xvector<2xi8>>
func.func @negative_xfer_write_non_permutation_vector_element(
    %vec: vector<2x2xi8>, %mem: memref<2x2xvector<2xi8>>, %idx: index) {
  vector.transfer_write %vec, %mem[%idx, %idx] {
    permutation_map = affine_map<(d0, d1) -> (d0)>
  } : vector<2x2xi8>, memref<2x2xvector<2xi8>>
  return
}

// CHECK-LABEL:   func.func @negative_xfer_read_bcast_dims_vector_element
//       CHECK:     vector.transfer_read {{.*}}permutation_map{{.*}} : memref<4x4xvector<2xi8>>, vector<3x4x2xi8>
//  CHECK-NEXT:     return
func.func @negative_xfer_read_bcast_dims_vector_element(
    %mem: memref<4x4xvector<2xi8>>, %pad: vector<2xi8>, %idx: index) -> vector<3x4x2xi8> {
  %res = vector.transfer_read %mem[%idx, %idx], %pad {
    in_bounds = [true, true],
    permutation_map = affine_map<(d0, d1) -> (0, d1)>
  } : memref<4x4xvector<2xi8>>, vector<3x4x2xi8>
  return %res : vector<3x4x2xi8>
}

///----------------------------------------------------------------------------------------
//  TD sequence
///----------------------------------------------------------------------------------------
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%module_op: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %module_op
      : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f {
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op
    transform.yield
  }
}
