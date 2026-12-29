// RUN: mlir-opt %s --xevm-attach-target='module=xevm_* O=3 chip=pvc' -convert-vector-to-xegpu -split-input-file | FileCheck %s --check-prefixes=LOAD-ND,CHECK
// RUN: mlir-opt %s -convert-vector-to-xegpu -split-input-file | FileCheck %s --check-prefixes=LOAD-GATHER,CHECK

gpu.module @xevm_module {
gpu.func @load_1D_vector(%source: memref<8x16x32xf32>, %offset: index,
    %source_i4: memref<16x128xi4>,
    %source_i4_off: memref<16x120xi4, strided<[128, 1], offset: 8>>,
    %source_i4_dyn: memref<16x120xi4, strided<[?, 1], offset: ?>>)
    -> (vector<16xf32>, vector<32xi4>, vector<32xi4>, vector<32xi4>,
        vector<32xi4>) {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {in_bounds = [true]} : memref<8x16x32xf32>, vector<16xf32>
  %c0_i4 = arith.constant 0 : i4
  %c8 = arith.constant 8 : index
  %1 = vector.transfer_read %source_i4[%offset, %offset], %c0_i4
    {in_bounds = [true]} : memref<16x128xi4>, vector<32xi4>
  %2 = vector.transfer_read %source_i4[%offset, %c8], %c0_i4
    {in_bounds = [true]} : memref<16x128xi4>, vector<32xi4>
  %3 = vector.transfer_read %source_i4_off[%offset, %offset], %c0_i4
    {in_bounds = [true]}
    : memref<16x120xi4, strided<[128, 1], offset: 8>>, vector<32xi4>
  %4 = vector.transfer_read %source_i4_dyn[%offset, %offset], %c0_i4
    {in_bounds = [true]}
    : memref<16x120xi4, strided<[?, 1], offset: ?>>, vector<32xi4>
  gpu.return %0, %1, %2, %3, %4 : vector<16xf32>, vector<32xi4>, vector<32xi4>,
    vector<32xi4>, vector<32xi4>
}

// On 16 lanes, a 32 x i4 row is one byte per lane, narrower than any 2D block.
// It is read with the 1D block read, which needs an in-bounds read and a
// 4-byte aligned address. Column 8 and memref offset 8 each add 4 bytes. A
// dynamic column, offset or stride is assumed to be aligned.
// LOAD-ND-LABEL:  @load_1D_vector(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// LOAD-ND-SAME:   %[[OFFSET:.+]]: index
// LOAD-ND-SAME:   %[[SRC_I4:[a-zA-Z0-9_]+]]: memref<16x128xi4>
// LOAD-ND-SAME:   %[[SRC_I4_OFF:[a-zA-Z0-9_]+]]: memref<16x120xi4, strided<[128, 1], offset: 8>>
// LOAD-ND-SAME:   %[[SRC_I4_DYN:[a-zA-Z0-9_]+]]: memref<16x120xi4, strided<[?, 1], offset: ?>>
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFFSET]], 0, 0] [1, 16, 32] [1, 1, 1]
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFFSET]], %[[OFFSET]]]
// LOAD-ND-SAME:     -> vector<1x16xf32>
// LOAD-ND:        %[[RES:.+]] = vector.shape_cast %[[VEC]] : vector<1x16xf32> to vector<16xf32>
// LOAD-ND:        %[[DESC_I4:.+]] = xegpu.create_nd_tdesc %[[SRC_I4]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x32xi4, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        xegpu.load_nd %[[DESC_I4]][%[[OFFSET]], %[[OFFSET]]]
// LOAD-ND-SAME:     -> vector<1x32xi4>
// LOAD-ND:        %[[DESC_I4_C8:.+]] = xegpu.create_nd_tdesc %[[SRC_I4]]
// LOAD-ND:        xegpu.load_nd %[[DESC_I4_C8]][%[[OFFSET]], 8]
// LOAD-ND-SAME:     -> vector<1x32xi4>
// LOAD-ND:        xegpu.create_nd_tdesc %[[SRC_I4_OFF]]
// LOAD-ND:        xegpu.load_nd {{.*}} -> vector<1x32xi4>
// LOAD-ND:        xegpu.create_nd_tdesc %[[SRC_I4_DYN]]
// LOAD-ND:        xegpu.load_nd {{.*}} -> vector<1x32xi4>
// LOAD-ND:        return %[[RES]]

// LOAD-GATHER-LABEL:  @load_1D_vector(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<16xi1>
// LOAD-GATHER:        %[[STEP:.+]] = vector.step : vector<16xindex>
// LOAD-GATHER-COUNT-2: arith.muli {{.*}} : index
// LOAD-GATHER-COUNT-2: arith.addi {{.*}} : index
// LOAD-GATHER:        %[[SPLAT:.+]] = vector.broadcast {{.*}}:  index to vector<16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[SPLAT]], %[[STEP]] : vector<16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<8x16x32xf32> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
// LOAD-GATHER-NOT:    xegpu.load_nd
// LOAD-GATHER-COUNT-4: xegpu.load {{.*}} -> vector<32xi4>
}

// -----
gpu.module @xevm_module {
gpu.func @load_1D_vector_unsupported_block_width(%source: memref<8x16x32xf32>,
    %offset: index, %source_i4: memref<16x128xi4>,
    %source_i4_off: memref<16x120xi4, strided<[128, 1], offset: 2>>,
    %source_i4_3d: memref<2x16x128xi4, strided<[2050, 128, 1]>>)
    -> (vector<8xf32>, vector<32xi4>, vector<32xi4>, vector<16xi4>,
        vector<32xi4>, vector<32xi4>) {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {in_bounds = [true]} : memref<8x16x32xf32>, vector<8xf32>
  %c0_i4 = arith.constant 0 : i4
  %c2 = arith.constant 2 : index
  %1 = vector.transfer_read %source_i4[%offset, %c2], %c0_i4
    {in_bounds = [true]} : memref<16x128xi4>, vector<32xi4>
  %2 = vector.transfer_read %source_i4[%offset, %offset], %c0_i4
    {in_bounds = [false]} : memref<16x128xi4>, vector<32xi4>
  %3 = vector.transfer_read %source_i4[%offset, %offset], %c0_i4
    {in_bounds = [true]} : memref<16x128xi4>, vector<16xi4>
  %4 = vector.transfer_read %source_i4_off[%offset, %offset], %c0_i4
    {in_bounds = [true]}
    : memref<16x120xi4, strided<[128, 1], offset: 2>>, vector<32xi4>
  %5 = vector.transfer_read %source_i4_3d[%offset, %offset, %offset], %c0_i4
    {in_bounds = [true]}
    : memref<2x16x128xi4, strided<[2050, 128, 1]>>, vector<32xi4>
  gpu.return %0, %1, %2, %3, %4, %5
    : vector<8xf32>, vector<32xi4>, vector<32xi4>, vector<16xi4>,
      vector<32xi4>, vector<32xi4>
}

// Borrowing a unit dimension would ask for a <1x8> f32 tile, and a 2D block
// load needs a block width that is a multiple of 16 f32 elements, so the 1D
// transfer stays on the scattered path even with block-load support.
// The 32 x i4 rows are one byte per lane, but the 1D block read cannot serve
// them either. It has no boundary check, so it cannot take a read that may go
// out of bounds. Its address must be 4-byte aligned. Column 2 and memref
// offset 2 each add 1 byte. The outer stride of 2050 elements can add an odd
// number of bytes.
// A 16 x i4 row is half a byte per lane.
// CHECK-LABEL:  @load_1D_vector_unsupported_block_width(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} : i64, vector<8xindex>, vector<8xi1> -> vector<8xf32>
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} : i64, vector<32xindex>, vector<32xi1> -> vector<32xi4>
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} : i64, vector<32xindex>, vector<32xi1> -> vector<32xi4>
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} : i64, vector<16xindex>, vector<16xi1> -> vector<16xi4>
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} : i64, vector<32xindex>, vector<32xi1> -> vector<32xi4>
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} : i64, vector<32xindex>, vector<32xi1> -> vector<32xi4>
// CHECK-NOT:    xegpu.load_nd
// CHECK:        gpu.return
}

// -----
gpu.module @xevm_module {
gpu.func @load_2D_vector(%source: memref<8x16x32xf32>,
    %offset: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {in_bounds = [true, true]} : memref<8x16x32xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_2D_vector(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// LOAD-ND-SAME:   %[[OFFSET:.+]]: index
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFFSET]], 0, 0] [1, 16, 32] [1, 1, 1] : memref<8x16x32xf32> to memref<16x32xf32, strided<[32, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]] : memref<16x32xf32, strided<[32, 1], offset: ?>> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFFSET]], %[[OFFSET]]]{{.*}}-> vector<8x16xf32>
// LOAD-ND:        return %[[VEC]]

// LOAD-GATHER-LABEL:  @load_2D_vector(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// LOAD-GATHER-COUNT2: vector.step
// LOAD-GATHER-COUNT2: vector.shape_cast
// LOAD-GATHER-COUNT2: vector.broadcast
// LOAD-GATHER-COUNT2: arith.muli {{.*}} : index
// LOAD-GATHER-COUNT2: arith.addi {{.*}} : index
// LOAD-GATHER:        %[[SPLAT:.+]] = vector.broadcast {{.*}}: index to vector<8x16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[SPLAT]], {{.*}}: vector<8x16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<8x16x32xf32> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_zero_pad_out_of_bounds(%source: memref<32x64xf32>,
    %offset: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset], %c0
    {in_bounds = [false, true]} : memref<32x64xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_zero_pad_out_of_bounds(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<32x64xf32>,
// LOAD-ND-SAME:   %[[OFFSET:.+]]: index
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// LOAD-ND-SAME:     memref<32x64xf32> -> !xegpu.tensor_desc<8x16xf32>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFFSET]], %[[OFFSET]]]{{.*}}-> vector<8x16xf32>
// LOAD-ND:        return %[[VEC]]

// Only the outer dimension is out of bounds, so its 1D mask is spread over the
// full vector shape.
// LOAD-GATHER-LABEL:  @load_zero_pad_out_of_bounds(
// LOAD-GATHER:        %[[CMP:.+]] = arith.cmpi ult, {{.*}} : vector<8xindex>
// LOAD-GATHER:        %[[CAST:.+]] = vector.shape_cast %[[CMP]] : vector<8xi1> to vector<8x1xi1>
// LOAD-GATHER:        %[[MASK:.+]] = vector.broadcast %[[CAST]] : vector<8x1xi1> to vector<8x16xi1>
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load {{.*}}, %[[MASK]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf32>
// LOAD-GATHER:        arith.select %[[MASK]], %[[VEC]], %{{.+}} : vector<8x16xi1>, vector<8x16xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_transposed(%source: memref<32x64xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%i, %j], %c0
    {permutation_map = affine_map<(d0, d1) -> (d1, d0)>,
    in_bounds = [true, true]} : memref<32x64xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_transposed(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<32x64xf32>,
// LOAD-ND-SAME:   %[[OFFSET1:.+]]: index,
// LOAD-ND-SAME:   %[[OFFSET2:.+]]: index
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// LOAD-ND-SAME:     memref<32x64xf32> -> !xegpu.tensor_desc<16x8xf32
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFFSET1]], %[[OFFSET2]]]
// LOAD-ND-SAME:     -> vector<16x8xf32>
// LOAD-ND:        %[[VEC_TRANSPOSED:.+]] = vector.transpose %[[VEC]], [1, 0] : vector<16x8xf32> to vector<8x16xf32>
// LOAD-ND:        return %[[VEC_TRANSPOSED]]

// LOAD-GATHER-LABEL:  @load_transposed(
// LOAD-GATHER-SAME:    %[[SRC:.+]]: memref<32x64xf32>,
// LOAD-GATHER:         %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// LOAD-GATHER-COUNT2:  vector.step
// LOAD-GATHER-COUNT2:  vector.shape_cast
// LOAD-GATHER-COUNT2: vector.broadcast
// LOAD-GATHER-COUNT2: arith.muli {{.*}} : index
// LOAD-GATHER-COUNT2: arith.addi {{.*}} : index
// LOAD-GATHER:        %[[BCAST2:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[BCAST2]], {{.*}}: vector<8x16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.*]] = memref.extract_aligned_pointer_as_index %arg0 : memref<32x64xf32> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[LOAD:.*]] = xegpu.load %[[COLLAPSE_I]][%[[IDX]]], %[[CST]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_transpose_3d_memref(%source: memref<32x64x128xf32>,
    %i: index, %j: index, %k: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%i, %j, %k], %c0
    {permutation_map = affine_map<(d0, d1, d2) -> (d2, d1)>,
    in_bounds = [true, true]} : memref<32x64x128xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_transpose_3d_memref(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<32x64x128xf32>,
// LOAD-ND-SAME:   %[[OFF0:.+]]: index, %[[OFF1:.+]]: index, %[[OFF2:.+]]: index) -> vector<8x16xf32> {
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFF0]], 0, 0] [1, 64, 128] [1, 1, 1] : memref<32x64x128xf32> to memref<64x128xf32, strided<[128, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]] : memref<64x128xf32, strided<[128, 1], offset: ?>> -> !xegpu.tensor_desc<16x8xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFF1]], %[[OFF2]]]
// LOAD-ND-SAME:     : !xegpu.tensor_desc<16x8xf32, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<16x8xf32>
// LOAD-ND:        %[[VEC_TRANSPOSED:.+]] = vector.transpose %[[VEC]], [1, 0] : vector<16x8xf32> to vector<8x16xf32>

// LOAD-GATHER-LABEL:  @load_transpose_3d_memref(
// LOAD-GATHER-SAME:    %[[SRC:.+]]: memref<32x64x128xf32>,
// LOAD-GATHER-SAME:    %[[OFF1:.+]]: index, %[[OFF2:.+]]: index, %[[OFF3:.+]]: index
// LOAD-GATHER:         %[[BCAST3:.+]] = vector.broadcast %{{.*}} : index to vector<8x16xindex>
// LOAD-GATHER:         %[[IDX:.+]] = arith.addi %[[BCAST3]], %{{.*}} : vector<8x16xindex>
// LOAD-GATHER:         %[[INTPTR:.*]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<32x64x128xf32> -> index
// LOAD-GATHER-NEXT:    %[[I64PTR:.+]] = arith.index_cast %[[INTPTR]] : index to i64
// LOAD-GATHER-NEXT:    %[[LOAD:.*]] = xegpu.load %[[I64PTR]][%[[IDX]]], %{{.*}} : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf32>
}

// -----
// A high-dim load whose innermost two dims are transposed lowers to an
// (untransposed) nd block load followed by a vector.transpose of the last two
// dims.
gpu.module @xevm_module {
gpu.func @load_high_dim_transposed(%source: memref<2x2x64x128xf16>,
    %offset: index) -> vector<1x1x64x128xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%offset, %offset, %offset, %offset], %c0
    {permutation_map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>,
    in_bounds = [true, true, true, true]}
    : memref<2x2x64x128xf16>, vector<1x1x64x128xf16>
  gpu.return %0 : vector<1x1x64x128xf16>
}

// LOAD-ND-LABEL:  @load_high_dim_transposed(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<2x2x64x128xf16>,
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]] : memref<2x2x64x128xf16>
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x1x128x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]]
// LOAD-ND-SAME:     -> vector<1x1x128x64xf16>
// LOAD-ND:        vector.transpose %[[VEC]], [0, 1, 3, 2] : vector<1x1x128x64xf16> to vector<1x1x64x128xf16>

// LOAD-GATHER-LABEL:  @load_high_dim_transposed(
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load {{.*}} : i64, vector<1x1x64x128xindex>, vector<1x1x64x128xi1> -> vector<1x1x64x128xf16>
}

// -----
// A permutation the nd block load cannot realize falls back to the scattered
// load, which walks each vector dimension at the stride of the memref dimension
// the map has it read: 1 for d2, 8192 for d0 and 128 for d1 here.
gpu.module @xevm_module {
gpu.func @load_rotated_dims(%source: memref<32x64x128xf32>,
    %i: index, %j: index, %k: index) -> vector<2x4x8xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%i, %j, %k], %c0
    {permutation_map = affine_map<(d0, d1, d2) -> (d2, d0, d1)>,
    in_bounds = [true, true, true]} : memref<32x64x128xf32>, vector<2x4x8xf32>
  gpu.return %0 : vector<2x4x8xf32>
}

// CHECK-LABEL:  @load_rotated_dims(
// CHECK:        %[[STRIDE_D1:.+]] = arith.constant dense<128> : vector<8xindex>
// CHECK:        %[[STRIDE_D0:.+]] = arith.constant dense<8192> : vector<4xindex>
// CHECK:        %[[STEP_D2:.+]] = vector.step : vector<2xindex>
// CHECK:        %[[STEP_D0:.+]] = vector.step : vector<4xindex>
// CHECK:        %[[STEP_D1:.+]] = vector.step : vector<8xindex>
// CHECK:        arith.muli %[[STEP_D0]], %[[STRIDE_D0]] : vector<4xindex>
// CHECK:        arith.muli %[[STEP_D1]], %[[STRIDE_D1]] : vector<8xindex>
// CHECK:        %[[VEC:.+]] = xegpu.load {{.*}} -> vector<2x4x8xf32>
// CHECK:        return %[[VEC]]
}

// -----
// A broadcast dimension holds no data of its own, so the load shrinks to a
// single element along it - here a 1x64 block over (d1, d2), transposed into
// the vector order the map asks for - and a vector.broadcast stretches it back.
gpu.module @xevm_module {
gpu.func @load_broadcast_innermost_dim(%source: memref<256x32x512xf16>,
    %e: index, %g: index, %n: index) -> vector<64x64xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%e, %g, %n], %c0
    {permutation_map = affine_map<(d0, d1, d2) -> (d2, 0)>,
    in_bounds = [true, true]} : memref<256x32x512xf16>, vector<64x64xf16>
  gpu.return %0 : vector<64x64xf16>
}

// LOAD-ND-LABEL:  @load_broadcast_innermost_dim(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<256x32x512xf16>,
// LOAD-ND-SAME:   %[[E:.+]]: index, %[[G:.+]]: index, %[[N:.+]]: index
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[E]], 0, 0] [1, 32, 512] [1, 1, 1] : memref<256x32x512xf16> to memref<32x512xf16, strided<[512, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[G]], %[[N]]]
// LOAD-ND-SAME:     -> vector<1x64xf16>
// LOAD-ND:        %[[TRANS:.+]] = vector.transpose %[[VEC]], [1, 0] : vector<1x64xf16> to vector<64x1xf16>
// LOAD-ND:        %[[BCAST:.+]] = vector.broadcast %[[TRANS]] : vector<64x1xf16> to vector<64x64xf16>
// LOAD-ND:        return %[[BCAST]]

// LOAD-GATHER-LABEL:  @load_broadcast_innermost_dim(
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load {{.*}} : i64, vector<64xindex>, vector<64xi1> -> vector<64xf16>
// LOAD-GATHER:        %[[CAST:.+]] = vector.shape_cast %[[VEC]] : vector<64xf16> to vector<1x64xf16>
// LOAD-GATHER:        %[[TRANS:.+]] = vector.transpose %[[CAST]], [1, 0] : vector<1x64xf16> to vector<64x1xf16>
// LOAD-GATHER:        %[[BCAST:.+]] = vector.broadcast %[[TRANS]] : vector<64x1xf16> to vector<64x64xf16>
// LOAD-GATHER:        return %[[BCAST]]
}

// -----
// The dimension that holds the data need not be the innermost one. It is then
// strided, so the read falls to the scattered path: a <Nx1> block is the only
// one an nd load could fetch, and that is not a shape the layouts downstream can
// distribute.
gpu.module @xevm_module {
gpu.func @load_broadcast_outer_dim(%source: memref<256x512x32xf16>,
    %e: index, %n: index, %g: index) -> vector<64x16xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%e, %n, %g], %c0
    {permutation_map = affine_map<(d0, d1, d2) -> (d1, 0)>,
    in_bounds = [true, true]} : memref<256x512x32xf16>, vector<64x16xf16>
  gpu.return %0 : vector<64x16xf16>
}

// CHECK-LABEL:  @load_broadcast_outer_dim(
// CHECK-SAME:   %[[SRC:.+]]: memref<256x512x32xf16>,
// CHECK-SAME:   %[[E:.+]]: index, %[[N:.+]]: index, %[[G:.+]]: index
// CHECK:        %[[STRIDE:.+]] = arith.constant dense<32> : vector<64xindex>
// CHECK:        %[[STEP:.+]] = vector.step : vector<64xindex>
// CHECK:        arith.muli %[[STEP]], %[[STRIDE]] : vector<64xindex>
// CHECK:        %[[VEC:.+]] = xegpu.load {{.*}} -> vector<64xf16>
// CHECK:        %[[CAST:.+]] = vector.shape_cast %[[VEC]] : vector<64xf16> to vector<1x64xf16>
// CHECK:        %[[TRANS:.+]] = vector.transpose %[[CAST]], [1, 0] : vector<1x64xf16> to vector<64x1xf16>
// CHECK:        vector.broadcast %[[TRANS]] : vector<64x1xf16> to vector<64x16xf16>
}

// -----
gpu.module @xevm_module {
gpu.func @load_dynamic_source(%source: memref<?x?x?xf32>,
    %i: index, %j: index, %k: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%i, %j, %k], %c0
    {in_bounds = [true, true]} : memref<?x?x?xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}
// LOAD-ND-LABEL:  @load_dynamic_source(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<?x?x?xf32>,
// LOAD-ND-SAME:   %[[OFF0:.+]]: index, %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// LOAD-ND:        %{{.+}}, %{{.+}}, %[[SIZES:.+]]:3, %{{.+}}:3 = memref.extract_strided_metadata %[[SRC]]
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFF0]], 0, 0] [1, %[[SIZES]]#1, %[[SIZES]]#2] [1, 1, 1] : memref<?x?x?xf32> to memref<?x?xf32, strided<[?, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]] : memref<?x?xf32, strided<[?, 1], offset: ?>> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFF1]], %[[OFF2]]]{{.*}}-> vector<8x16xf32>
// LOAD-ND:        return %[[VEC]]

// LOAD-GATHER-LABEL:  @load_dynamic_source(
// LOAD-GATHER-SAME:   %[[ARG0:.+]]: memref<?x?x?xf32>,
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// LOAD-GATHER:        memref.extract_strided_metadata %[[ARG0]]
// LOAD-GATHER-COUNT2: vector.step
// LOAD-GATHER-COUNT2: vector.shape_cast
// LOAD-GATHER-COUNT2: vector.broadcast
// LOAD-GATHER-COUNT2: arith.muli {{.*}} : index
// LOAD-GATHER-COUNT2: arith.addi {{.*}} : index
// LOAD-GATHER:        %[[BROADIDX:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// LOAD-GATHER:        %[[FINALIDX:.+]] = arith.addi %[[BROADIDX]], {{.*}} : vector<8x16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[ARG0]] : memref<?x?x?xf32> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[RES:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[FINALIDX]]{{\]}}, %[[CST]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf32>
// LOAD-GATHER:        gpu.return %[[RES]] : vector<8x16xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_dynamic_source2(%source: memref<?x8x16xf32>,
    %i: index, %j: index, %k: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%i, %j, %k], %c0
    {in_bounds = [true, true]} : memref<?x8x16xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_dynamic_source2(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<?x8x16xf32>,
// LOAD-ND-SAME:   %[[OFF0:.+]]: index, %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFF0]], 0, 0] [1, 8, 16] [1, 1, 1] : memref<?x8x16xf32> to memref<8x16xf32, strided<[16, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.*]] = xegpu.create_nd_tdesc %[[COLLAPSED]] : memref<8x16xf32, strided<[16, 1], offset: ?>> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%{{.*}}, %{{.*}}] : !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<8x16xf32>
// LOAD-ND:        return %[[VEC]] : vector<8x16xf32>

// LOAD-GATHER-LABEL:  @load_dynamic_source2(
// LOAD-GATHER-DAG:    %[[CST_0:.+]] = arith.constant dense<true> : vector<8x16xi1>
// LOAD-GATHER-COUNT2: vector.step
// LOAD-GATHER-COUNT2: vector.shape_cast
// LOAD-GATHER-COUNT2: vector.broadcast
// LOAD-GATHER-COUNT2: arith.muli {{.*}} : index
// LOAD-GATHER-COUNT2: arith.addi {{.*}} : index
// LOAD-GATHER-DAG:    %[[BCASTIDX:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// LOAD-GATHER-DAG:    %[[OFFSETS:.+]] = arith.addi %[[BCASTIDX]], {{.*}} : vector<8x16xindex>
// LOAD-GATHER-DAG:    %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %arg0 : memref<?x8x16xf32> -> index
// LOAD-GATHER-DAG:    %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[OFFSETS]]{{\]}}, %[[CST_0]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_dynamic_source3(%source: memref<?x?x?x?x?xf32>,
    %i: index, %j: index, %k: index, %l: index, %m: index) -> vector<2x4x8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%i, %j, %k, %l, %m], %c0
    {in_bounds = [true, true, true, true]} : memref<?x?x?x?x?xf32>, vector<2x4x8x16xf32>
  gpu.return %0 : vector<2x4x8x16xf32>
}

// LOAD-ND-LABEL:  @load_dynamic_source3(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<?x?x?x?x?xf32>
// LOAD-ND:        %[[SUBVIEW:.+]] = memref.subview %[[SRC]]
// LOAD-ND-SAME:     to memref<?x?x?x?xf32, strided<[?, ?, ?, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SUBVIEW]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<2x4x8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]]
// LOAD-ND-SAME:     -> vector<2x4x8x16xf32>
// LOAD-ND:        return %[[VEC]]

// LOAD-GATHER-LABEL:  @load_dynamic_source3(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<?x?x?x?x?xf32>
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<2x4x8x16xi1>
// LOAD-GATHER:        memref.extract_strided_metadata %[[SRC]] : memref<?x?x?x?x?xf32> -> memref<f32>, index, index, index, index, index, index, index, index, index, index, index
// LOAD-GATHER-COUNT4: vector.step
// LOAD-GATHER-COUNT3: vector.broadcast
// LOAD-GATHER-COUNT4: vector.shape_cast
// LOAD-GATHER-COUNT4: vector.broadcast {{.*}} : vector<2x4x8x16xindex>
// LOAD-GATHER-COUNT3: arith.addi {{.*}} : vector<2x4x8x16xindex>
// LOAD-GATHER:        %[[SPLAT:.+]] = vector.broadcast {{.*}} : index to vector<2x4x8x16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[SPLAT]], {{.*}} : vector<2x4x8x16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<?x?x?x?x?xf32> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : i64, vector<2x4x8x16xindex>, vector<2x4x8x16xi1> -> vector<2x4x8x16xf32>
// LOAD-GATHER:        return %[[VEC]]
}

// -----
// Equal vector and memref rank: the whole memref stays the create_nd source.
gpu.module @xevm_module {
gpu.func @load_high_dim_dyn(%source: memref<?x?x8x16xf16>,
    %i: index, %j: index, %k: index, %l: index) -> vector<2x4x8x16xf16> {
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%i, %j, %k, %l], %pad
    {in_bounds = [true, true, true, true]}
    : memref<?x?x8x16xf16>, vector<2x4x8x16xf16>
  gpu.return %0 : vector<2x4x8x16xf16>
}

// LOAD-ND-LABEL:  @load_high_dim_dyn(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<?x?x8x16xf16>,
// LOAD-ND-SAME:   %[[OFF0:.+]]: index, %[[OFF1:.+]]: index, %[[OFF2:.+]]: index, %[[OFF3:.+]]: index
// LOAD-ND-NOT:    memref.subview
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]] : memref<?x?x8x16xf16> -> !xegpu.tensor_desc<2x4x8x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFF0]], %[[OFF1]], %[[OFF2]], %[[OFF3]]]{{.*}}-> vector<2x4x8x16xf16>
// LOAD-ND:        return %[[VEC]]

// LOAD-GATHER-LABEL:  @load_high_dim_dyn(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<?x?x8x16xf16>
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<2x4x8x16xi1>
// LOAD-GATHER:        memref.extract_strided_metadata %[[SRC]]
// LOAD-GATHER:        %[[PTR:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<?x?x8x16xf16> -> index
// LOAD-GATHER:        %[[PTR_I:.+]] = arith.index_cast %[[PTR]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[PTR_I]]{{\[}}%{{.+}}{{\]}}, %[[CST]] : i64, vector<2x4x8x16xindex>, vector<2x4x8x16xi1> -> vector<2x4x8x16xf16>
// LOAD-GATHER:        return %[[VEC]]
}

// -----
gpu.module @xevm_module {
gpu.func @load_high_dim_vector(%source: memref<16x32x64xf32>,
    %offset: index, %arg2: index) -> vector<8x16x32xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %arg2, %offset], %c0
    {in_bounds = [true, true, true]} : memref<16x32x64xf32>, vector<8x16x32xf32>
  gpu.return %0 : vector<8x16x32xf32>
}

// LOAD-ND-LABEL:  @load_high_dim_vector(
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %arg0 : memref<16x32x64xf32>
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<8x16x32xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]]
// LOAD-ND-SAME:     -> vector<8x16x32xf32>

// LOAD-GATHER-LABEL:  @load_high_dim_vector(
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16x32xi1>
// LOAD-GATHER:        %[[CST_0:.+]] = arith.constant dense<64> : vector<16xindex>
// LOAD-GATHER:        %[[CST_1:.+]] = arith.constant dense<2048> : vector<8xindex>
// LOAD-GATHER:        %[[C2048:.+]] = arith.constant 2048 : index
// LOAD-GATHER:        %[[C64:.+]] = arith.constant 64 : index
// LOAD-GATHER-COUNT3: vector.step
// LOAD-GATHER-COUNT3: vector.shape_cast
// LOAD-GATHER-COUNT3: vector.broadcast {{.*}} : vector<8x16x32xindex>
// LOAD-GATHER-COUNT2: arith.addi {{.*}} : vector<8x16x32xindex>
// LOAD-GATHER:        %[[BCASTOFF:.+]] = vector.broadcast {{.*}} : index to vector<8x16x32xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[BCASTOFF]], {{.*}} : vector<8x16x32xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %arg0 : memref<16x32x64xf32> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]][%[[IDX]]], %[[CST]] : i64, vector<8x16x32xindex>, vector<8x16x32xi1> -> vector<8x16x32xf32>
}

// -----
// The unit innermost dimension leaves a 16x1 f16 tile to transfer, and a 2D
// block load needs a block width that is a multiple of 16 f16 elements. The
// tile is strided in memory - its 16 rows are 1024 elements apart - so it is
// not a contiguous run either, and the read must use the scattered path rather
// than a block load whose shape no hardware instruction can provide.
gpu.module @xevm_module {
gpu.func @load_high_dim_unsupported_block_width(%source: memref<1x24x1024x1024xf16>,
    %offset: index) -> vector<1x8x16x1xf16> {
  %pad = ub.poison : f16
  %c0 = arith.constant 0 : index
  %0 = vector.transfer_read %source[%c0, %offset, %offset, %c0], %pad
    {in_bounds = [true, true, true, true]}
    : memref<1x24x1024x1024xf16>, vector<1x8x16x1xf16>
  gpu.return %0 : vector<1x8x16x1xf16>
}

// CHECK-LABEL:  @load_high_dim_unsupported_block_width(
// CHECK-SAME:   %[[SRC:.+]]: memref<1x24x1024x1024xf16>,
// CHECK-NOT:    xegpu.create_nd_tdesc
// CHECK-NOT:    xegpu.load_nd
// CHECK:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<1x24x1024x1024xf16> -> index
// CHECK:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]][%{{.+}}], %{{.+}} : i64, vector<1x8x16x1xindex>, vector<1x8x16x1xi1> -> vector<1x8x16x1xf16>
}

// -----
gpu.module @xevm_module {
gpu.func @load_8D_vector(%source: memref<2x2x2x2x2x2x2x2xf32>,
    %offset: index) -> vector<2x2x2x2x2x2x2x2xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset, %offset, %offset, %offset, %offset, %offset], %c0
    {in_bounds = [true, true, true, true, true, true, true, true]} : memref<2x2x2x2x2x2x2x2xf32>, vector<2x2x2x2x2x2x2x2xf32>
  gpu.return %0 : vector<2x2x2x2x2x2x2x2xf32>
}

// The innermost extent of 2 f32 elements is not a multiple of any block width
// the 2D block load supports (16 f32 elements), so the read uses the scattered
// path on every target.
// CHECK-LABEL:  @load_8D_vector(
// CHECK-SAME:   %[[SRC:.+]]: memref<2x2x2x2x2x2x2x2xf32>,
// CHECK-NOT:    xegpu.load_nd
// CHECK:        %[[CST:.+]] = arith.constant dense<true> : vector<2x2x2x2x2x2x2x2xi1>
// CHECK-COUNT-8: vector.step
// CHECK-COUNT-7: vector.shape_cast
// CHECK-COUNT-8: vector.broadcast {{.*}} to vector<2x2x2x2x2x2x2x2xindex>
// CHECK-COUNT-7: arith.addi {{.*}} : vector<2x2x2x2x2x2x2x2xindex>
// CHECK:        %[[SPLAT:.+]] = vector.broadcast {{.*}} : index to vector<2x2x2x2x2x2x2x2xindex>
// CHECK:        %[[IDX:.+]] = arith.addi %[[SPLAT]], {{.*}} : vector<2x2x2x2x2x2x2x2xindex>
// CHECK:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<2x2x2x2x2x2x2x2xf32> -> index
// CHECK:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]][%[[IDX]]], %[[CST]] : i64, vector<2x2x2x2x2x2x2x2xindex>, vector<2x2x2x2x2x2x2x2xi1> -> vector<2x2x2x2x2x2x2x2xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_transpose_f16(%source: memref<32x64xf16>,
    %offset: index) -> vector<8x16xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%offset, %offset], %c0
    {permutation_map = affine_map<(d0, d1) -> (d1, d0)>,
    in_bounds = [true, true]} : memref<32x64xf16>, vector<8x16xf16>
  gpu.return %0 : vector<8x16xf16>
}

// Unlike the f32 case above, a transposing block load of 16-bit elements needs
// a block 16 elements wide, so the 16x8 tile this read would have to fetch has
// no hardware block shape and the read uses the scattered path instead.
// CHECK-LABEL:  @load_transpose_f16(
// CHECK-SAME:    %[[SRC:.+]]: memref<32x64xf16>,
// CHECK-NOT:     xegpu.load_nd
// CHECK:         %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// CHECK-COUNT-2: vector.step
// CHECK:         vector.shape_cast
// CHECK-COUNT-2: vector.broadcast {{.*}} to vector<8x16xindex>
// CHECK:        %[[BCAST2:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// CHECK:        %[[IDX:.+]] = arith.addi %[[BCAST2]], {{.*}}: vector<8x16xindex>
// CHECK:        %[[COLLAPSE:.*]] = memref.extract_aligned_pointer_as_index %arg0 : memref<32x64xf16> -> index
// CHECK:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        %[[LOAD:.*]] = xegpu.load %[[COLLAPSE_I]][%[[IDX]]], %[[CST]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf16>
}

// -----
gpu.module @xevm_module {
gpu.func @load_out_of_bounds_non_zero_pad(%source: memref<32x64xf32>,
    %offset: index, %arg2: index, %pad: f32) -> (vector<8x16xf32>, vector<8x16xf32>) {
  %c1 = arith.constant 1.0 : f32
  %0 = vector.transfer_read %source[%offset, %arg2], %c1
    {in_bounds = [true, false]} : memref<32x64xf32>, vector<8x16xf32>
  %1 = vector.transfer_read %source[%arg2, %offset], %pad
    {in_bounds = [false, true]} : memref<32x64xf32>, vector<8x16xf32>
  gpu.return %0, %1 : vector<8x16xf32>, vector<8x16xf32>
}

// A non-zero padding does not match load_nd's implicit zero padding, so this
// takes the scattered path, where the padding is applied explicitly.
// CHECK-LABEL: @load_out_of_bounds_non_zero_pad(
// CHECK-COUNT-2: arith.select
// CHECK-NOT:     vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @load_out_of_bounds_1D_vector(%source: memref<8x16x32xf32>,
    %offset: index) -> vector<16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {in_bounds = [false]} : memref<8x16x32xf32>, vector<16xf32>
  gpu.return %0 : vector<16xf32>
}

// A 1D transfer borrows a unit dimension to reach an nd block load, whose
// descriptor carries the boundary check; the zero padding the transfer asks for
// is what load_nd fills out-of-bounds elements with anyway.
// LOAD-ND-LABEL:  @load_out_of_bounds_1D_vector(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// LOAD-ND-SAME:   %[[OFFSET:.+]]: index
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x16xf32>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFFSET]], %[[OFFSET]]]
// LOAD-ND-SAME:     -> vector<1x16xf32>
// LOAD-ND:        %[[RES:.+]] = vector.shape_cast %[[VEC]] : vector<1x16xf32> to vector<16xf32>
// LOAD-ND:        return %[[RES]]

// Without block-load support the out-of-bounds elements are masked off in the
// scattered path instead. The masked-off lanes of an xegpu.load are
// unspecified, hence the select applying the transfer's padding.
// LOAD-GATHER-LABEL:  @load_out_of_bounds_1D_vector(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// LOAD-GATHER-SAME:   %[[OFFSET:.+]]: index
// LOAD-GATHER-DAG:    %[[PAD:.+]] = arith.constant dense<0.000000e+00> : vector<16xf32>
// LOAD-GATHER-DAG:    %[[DIM:.+]] = arith.constant dense<32> : vector<16xindex>
// LOAD-GATHER:        %[[OFFSET_V:.+]] = vector.broadcast %[[OFFSET]] : index to vector<16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %{{.+}}, %[[OFFSET_V]] : vector<16xindex>
// LOAD-GATHER:        %[[MASK:.+]] = arith.cmpi ult, %[[IDX]], %[[DIM]] : vector<16xindex>
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load {{.*}}, %[[MASK]] : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
// LOAD-GATHER:        %[[RES:.+]] = arith.select %[[MASK]], %[[VEC]], %[[PAD]] : vector<16xi1>, vector<16xf32>
// LOAD-GATHER:        return %[[RES]]
}

// -----
gpu.module @xevm_module {
gpu.func @load_unit_1D_vector(%source: memref<8x16x32xf32>,
    %offset: index) -> f32 {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {in_bounds = [true]} : memref<8x16x32xf32>, vector<1xf32>
  %1 = vector.extract %0[0] : f32 from vector<1xf32>
  gpu.return %1 : f32
}

// A single-element transfer whose result is only extracted to a scalar touches
// one location, which the transfer's own indices name, so the load takes a
// scalar offset and mask - no descriptor, no lane vectors.
// CHECK-LABEL:  @load_unit_1D_vector(
// CHECK-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// CHECK-SAME:   %[[OFFSET:.+]]: index
// CHECK-NOT:    vector.step
// CHECK-DAG:    %[[MASK:.+]] = arith.constant true
// CHECK:        %[[PTR:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<8x16x32xf32> -> index
// CHECK:        %[[BASE:.+]] = arith.index_cast %[[PTR]] : index to i64
// CHECK:        %[[RES:.+]] = xegpu.load %[[BASE]][%{{.+}}], %[[MASK]] : i64, index, i1 -> f32
// CHECK:        return %[[RES]]
}

// -----
gpu.module @xevm_module {
gpu.func @load_out_of_bounds_unit_1D_vector(%source: memref<8x16x32xf32>,
    %offset: index) -> f32 {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {in_bounds = [false]} : memref<8x16x32xf32>, vector<1xf32>
  %1 = vector.extract %0[0] : f32 from vector<1xf32>
  gpu.return %1 : f32
}

// The mask keeps an out-of-bounds transfer from touching memory. A masked-off
// load is unspecified, so the padding is applied with a select.
// CHECK-LABEL:  @load_out_of_bounds_unit_1D_vector(
// CHECK-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// CHECK-SAME:   %[[OFFSET:.+]]: index
// CHECK-DAG:    %[[PAD:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:    %[[C32:.+]] = arith.constant 32 : index
// CHECK:        %[[MASK:.+]] = arith.cmpi ult, %[[OFFSET]], %[[C32]] : index
// CHECK:        %[[VAL:.+]] = xegpu.load %{{.+}}[%{{.+}}], %[[MASK]] : i64, index, i1 -> f32
// CHECK:        %[[RES:.+]] = arith.select %[[MASK]], %[[VAL]], %[[PAD]] : f32
// CHECK:        return %[[RES]]
}

// -----
gpu.module @xevm_module {
gpu.func @no_scalar_load_unit_1D_vector_used_as_vector(
    %source: memref<8x16x32xf32>, %offset: index) -> vector<1xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    : memref<8x16x32xf32>, vector<1xf32>
  gpu.return %0 : vector<1xf32>
}

// A unit-size vector genuinely used as a vector keeps the vector paths - only a
// read its consumers unwrap to a scalar becomes a scalar load. A <1x1> tile is
// no multiple of a 2D block width, so even with block-load support the read
// stays on the scattered path rather than becoming a <1x1> load_nd.
// CHECK-LABEL:  @no_scalar_load_unit_1D_vector_used_as_vector(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        vector.step : vector<1xindex>
// CHECK:        xegpu.load {{.*}} : i64, vector<1xindex>, vector<1xi1> -> vector<1xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_out_of_bounds_unit_1D_vector_dynamic(
    %source: memref<?xi32, strided<[1], offset: ?>>, %offset: index) -> i32 {
  %pad = ub.poison : i32
  %0 = vector.transfer_read %source[%offset], %pad
    : memref<?xi32, strided<[1], offset: ?>>, vector<1xi32>
  %1 = vector.extract %0[0] : i32 from vector<1xi32>
  gpu.return %1 : i32
}

// A poison padding leaves the masked-off value "don't care", so no select is
// needed. The extract of the broadcast folds away, leaving just the load - the
// form a lookup like this one had before it was vectorized.
// CHECK-LABEL:  @load_out_of_bounds_unit_1D_vector_dynamic(
// CHECK-SAME:   %[[SRC:.+]]: memref<?xi32, strided<[1], offset: ?>>,
// CHECK-SAME:   %[[OFFSET:.+]]: index
// CHECK-DAG:    %[[C0:.+]] = arith.constant 0 : index
// CHECK:        %[[DIM:.+]] = memref.dim %[[SRC]], %[[C0]] : memref<?xi32, strided<[1], offset: ?>>
// CHECK:        %[[MASK:.+]] = arith.cmpi ult, %[[OFFSET]], %[[DIM]] : index
// CHECK:        %[[RES:.+]] = xegpu.load %{{.+}}[%{{.+}}], %[[MASK]] : i64, index, i1 -> i32
// CHECK-NOT:    arith.select
// CHECK-NOT:    vector.broadcast
// CHECK:        return %[[RES]]
}

// -----
gpu.module @xevm_module {
gpu.func @load_out_of_bounds_unit_2D_vector(%source: memref<8x16xf32>,
    %offset: index) -> f32 {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset], %c0
    : memref<8x16xf32>, vector<1x1xf32>
  %1 = vector.extract %0[0, 0] : f32 from vector<1x1xf32>
  gpu.return %1 : f32
}

// A single element is a scalar load at any rank - a 1x1 block descriptor buys
// nothing. Each not-in-bounds dimension contributes a term to the mask.
// CHECK-LABEL:  @load_out_of_bounds_unit_2D_vector(
// CHECK-SAME:   %[[SRC:.+]]: memref<8x16xf32>,
// CHECK-SAME:   %[[OFFSET:.+]]: index
// CHECK-NOT:    xegpu.load_nd
// CHECK-DAG:    %[[PAD:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:    %[[C8:.+]] = arith.constant 8 : index
// CHECK-DAG:    %[[C16:.+]] = arith.constant 16 : index
// CHECK:        %[[M0:.+]] = arith.cmpi ult, %[[OFFSET]], %[[C8]] : index
// CHECK:        %[[M1:.+]] = arith.cmpi ult, %[[OFFSET]], %[[C16]] : index
// CHECK:        %[[MASK:.+]] = arith.andi %[[M0]], %[[M1]] : i1
// CHECK:        %[[VAL:.+]] = xegpu.load %{{.+}}[%{{.+}}], %[[MASK]] : i64, index, i1 -> f32
// CHECK:        %[[RES:.+]] = arith.select %[[MASK]], %[[VAL]], %[[PAD]] : f32
// CHECK:        return %[[RES]]
}

// -----
gpu.module @xevm_module {
gpu.func @no_load_with_mask(%source : memref<4xf32>,
    %offset : index) -> vector<4xf32> {
  %c0 = arith.constant 0.0 : f32
  %mask = arith.constant dense<[0, 1, 0, 1]> : vector<4xi1>
  %0 = vector.transfer_read %source[%offset], %c0, %mask
    {in_bounds = [true]} : memref<4xf32>, vector<4xf32>
  gpu.return %0 : vector<4xf32>
}

// CHECK-LABEL:  @no_load_with_mask(
// CHECK:        vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @no_load_tensor(%source: tensor<32x64xf32>,
    %offset: index, %arg2: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %arg2], %c0
    {in_bounds = [true, true]} : tensor<32x64xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_tensor(
// CHECK:        vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @no_load_non_unit_inner_stride(
    %source: memref<32xf32, strided<[?], offset: ?>>,
    %offset: index) -> vector<8xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset], %c0 {in_bounds = [true]}
    : memref<32xf32, strided<[?], offset: ?>>, vector<8xf32>
  gpu.return %0 : vector<8xf32>
}

// CHECK-LABEL:  @no_load_non_unit_inner_stride(
// CHECK:        vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @no_load_unsupported_map(%source: memref<16x32x64xf32>,
    %offset: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset, %offset], %c0
    {permutation_map = affine_map<(d0, d1, d2) -> (d0, d2)>,
    in_bounds = [true, true]} : memref<16x32x64xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_unsupported_map(
// CHECK:        vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @load_from_subview_1D(%source: memref<4096x4096xf16>, %off1: index, %off2: index) -> vector<16xf16> {
  %c0 = arith.constant 0.0 : f16
  %subview = memref.subview %source[%off1, %off2] [256, 256] [1, 1] : memref<4096x4096xf16> to memref<256x256xf16, strided<[4096, 1], offset: ?>>
  %0 = vector.transfer_read %subview[%off2, %off2], %c0
    {in_bounds = [true]} : memref<256x256xf16, strided<[4096, 1], offset: ?>>, vector<16xf16>
  gpu.return %0 : vector<16xf16>
}

// LOAD-ND-LABEL:  @load_from_subview_1D(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<4096x4096xf16>,
// LOAD-ND-SAME:   %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// LOAD-ND:        %[[SUBVIEW:.+]] = memref.subview %[[SRC]][%[[OFF1]], %[[OFF2]]] [256, 256] [1, 1]
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SUBVIEW]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFF2]], %[[OFF2]]]
// LOAD-ND-SAME:     -> vector<1x16xf16>
// LOAD-ND:        vector.shape_cast %[[VEC]] : vector<1x16xf16> to vector<16xf16>

// LOAD-GATHER-LABEL:  @load_from_subview_1D(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<4096x4096xf16>,
// LOAD-GATHER-SAME:   %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<16xi1>
// LOAD-GATHER:        %[[SUBVIEW:.+]] = memref.subview %[[SRC]][%[[OFF1]], %[[OFF2]]] [256, 256] [1, 1] : memref<4096x4096xf16> to memref<256x256xf16, strided<[4096, 1], offset: ?>>
// LOAD-GATHER:        %[[BB:.+]], %[[OFFSET:.+]],{{.*}},{{.*}} = memref.extract_strided_metadata %[[SUBVIEW]] : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> memref<f16>, index, index, index, index, index
// LOAD-GATHER:        %[[STEP:.+]] = vector.step : vector<16xindex>
// LOAD-GATHER:        arith.muli {{.*}} : index
// LOAD-GATHER:        arith.addi %[[OFFSET]]{{.*}} : index
// LOAD-GATHER:        arith.addi {{.*}} : index
// LOAD-GATHER:        %[[SPLAT:.+]] = vector.broadcast {{.*}}:  index to vector<16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[SPLAT]], %[[STEP]] : vector<16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SUBVIEW]] : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : i64, vector<16xindex>, vector<16xi1> -> vector<16xf16>
}

// -----
gpu.module @xevm_module {
gpu.func @load_from_subview_2D(%source: memref<4096x4096xf16>, %off1: index, %off2: index) -> vector<8x16xf16> {
  %c0 = arith.constant 0.0 : f16
  %subview = memref.subview %source[%off1, %off2] [256, 256] [1, 1] : memref<4096x4096xf16> to memref<256x256xf16, strided<[4096, 1], offset: ?>>
  %0 = vector.transfer_read %subview[%off2, %off2], %c0
    {in_bounds = [true, true]} : memref<256x256xf16, strided<[4096, 1], offset: ?>>, vector<8x16xf16>
  gpu.return %0 : vector<8x16xf16>
}

// LOAD-ND-LABEL:  @load_from_subview_2D(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<4096x4096xf16>,
// LOAD-ND-SAME:   %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// LOAD-ND:        %[[SUBVIEW:.+]] = memref.subview %[[SRC]][%[[OFF1]], %[[OFF2]]] [256, 256] [1, 1] : memref<4096x4096xf16> to memref<256x256xf16, strided<[4096, 1], offset: ?>>
// LOAD-ND:        %[[DESC:.*]] = xegpu.create_nd_tdesc %[[SUBVIEW]] : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> !xegpu.tensor_desc<8x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[OFF2]], %[[OFF2]]]{{.*}}-> vector<8x16xf16>
// LOAD-ND:        return %[[VEC]]

// LOAD-GATHER-LABEL:  @load_from_subview_2D(
// LOAD-GATHER-SAME:   %[[SRC:.+]]: memref<4096x4096xf16>,
// LOAD-GATHER-SAME:   %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// LOAD-GATHER:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// LOAD-GATHER:        %[[SUBVIEW:.+]] = memref.subview %[[SRC]][%[[OFF1]], %[[OFF2]]] [256, 256] [1, 1] : memref<4096x4096xf16> to memref<256x256xf16, strided<[4096, 1], offset: ?>>
// LOAD-GATHER:        %[[BB:.+]], %[[OFFSET:.+]],{{.*}},{{.*}} = memref.extract_strided_metadata %[[SUBVIEW]] : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> memref<f16>, index, index, index, index, index
// LOAD-GATHER-COUNT2: vector.step
// LOAD-GATHER-COUNT2: vector.shape_cast
// LOAD-GATHER-COUNT2: vector.broadcast
// LOAD-GATHER-COUNT2: arith.muli {{.*}} : index
// LOAD-GATHER-COUNT2: arith.addi {{.*}} : index
// LOAD-GATHER:        %[[SPLAT:.+]] = vector.broadcast {{.*}}:  index to vector<8x16xindex>
// LOAD-GATHER:        %[[IDX:.+]] = arith.addi %[[SPLAT]], {{.*}} : vector<8x16xindex>
// LOAD-GATHER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SUBVIEW]] : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> index
// LOAD-GATHER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// LOAD-GATHER:        %[[VEC:.+]] = xegpu.load %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : i64, vector<8x16xindex>, vector<8x16xi1> -> vector<8x16xf16>
}

// -----
gpu.module @xevm_module {
gpu.func @load_2D_vector_addrspace3(%source: memref<16x32xf32, 3>,
    %offset: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset], %c0
    {in_bounds = [true, true]} : memref<16x32xf32, 3>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL: @load_2D_vector_addrspace3
// CHECK-SAME: %[[SOURCE:.+]]: memref<16x32xf32, 3>
// CHECK-SAME: %[[OFFSET:.+]]: index
// CHECK: %[[MEM_DESC:.+]] = xegpu.create_mem_desc %[[SOURCE]] : memref<16x32xf32, 3> -> !xegpu.mem_desc<16x32xf32>
// CHECK: %[[DATA:.+]] = xegpu.load_matrix %[[MEM_DESC]][%[[OFFSET]], %[[OFFSET]]] : !xegpu.mem_desc<16x32xf32>, index, index -> vector<8x16xf32>
// CHECK: gpu.return %[[DATA]] : vector<8x16xf32>
}

// -----
gpu.module @xevm_module {
gpu.func @load_1D_vector_addrspace3(%source: memref<32xf32, 3>,
    %offset: index) -> vector<8xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset], %c0
    {in_bounds = [true]} : memref<32xf32, 3>, vector<8xf32>
  gpu.return %0 : vector<8xf32>
}

// CHECK-LABEL: @load_1D_vector_addrspace3
// CHECK-SAME: %[[SOURCE:.+]]: memref<32xf32, 3>
// CHECK-SAME: %[[OFFSET:.+]]: index
// CHECK: %[[MEM_DESC:.+]] = xegpu.create_mem_desc %[[SOURCE]] : memref<32xf32, 3> -> !xegpu.mem_desc<32xf32>
// CHECK: %[[DATA:.+]] = xegpu.load_matrix %[[MEM_DESC]][%[[OFFSET]]] : !xegpu.mem_desc<32xf32>, index -> vector<8xf32>
// CHECK: gpu.return %[[DATA]] : vector<8xf32>
}

// -----
// memref.alloca with the default address space is promoted to SLM
// (address space 3) so that the transfer_read can be lowered to
// xegpu.load_matrix.
gpu.module @xevm_module {
gpu.func @load_2D_vector_alloca_promoted_to_slm(%offset: index)
    -> vector<8x16xf32> {
  %buf = memref.alloca() : memref<16x32xf32>
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %buf[%offset, %offset], %c0
    {in_bounds = [true, true]} : memref<16x32xf32>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL: @load_2D_vector_alloca_promoted_to_slm
// CHECK: %[[BUF:.+]] = memref.alloca() : memref<16x32xf32, 3>
// CHECK: %[[MEM_DESC:.+]] = xegpu.create_mem_desc %[[BUF]] : memref<16x32xf32, 3> -> !xegpu.mem_desc<16x32xf32>
// CHECK: xegpu.load_matrix %[[MEM_DESC]]
}

// -----
// memref.alloca is unconditionally promoted to SLM (address space 3) and,
// lowered to xegpu.load_matrix.
gpu.module @xevm_module {
gpu.func @load_1D_vector_alloca_promoted_to_slm(%offset: index)
    -> vector<8xf32> {
  %buf = memref.alloca() : memref<16xf32>
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %buf[%offset], %c0
    {in_bounds = [true]} : memref<16xf32>, vector<8xf32>
  gpu.return %0 : vector<8xf32>
}

// CHECK-LABEL: @load_1D_vector_alloca_promoted_to_slm
// CHECK: %[[BUF:.+]] = memref.alloca() : memref<16xf32, 3>
// CHECK: %[[MEM_DESC:.+]] = xegpu.create_mem_desc %[[BUF]] : memref<16xf32, 3> -> !xegpu.mem_desc<16xf32>
// CHECK: xegpu.load_matrix %[[MEM_DESC]]
}

// -----
gpu.module @xevm_module {
gpu.func @load_0D_memref_unsupported(%source: memref<f16>) -> vector<f16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[], %c0 : memref<f16>, vector<f16>
  gpu.return %0 : vector<f16>
}

// CHECK-LABEL: @load_0D_memref_unsupported
// CHECK: vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @load_0D_vector_unsupported(%source: memref<3xf32>,
    %offset: index) -> vector<f32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset], %c0
    : memref<3xf32>, vector<f32>
  gpu.return %0 : vector<f32>
}

// CHECK-LABEL: @load_0D_vector_unsupported
// CHECK: vector.transfer_read
}

// -----
gpu.module @xevm_module {
gpu.func @transpose_1x1024x24x64(
    %arg0: memref<1x1024x24x64xf16>,
    %arg1: memref<1x24x1024x64xf16>) kernel
    attributes {known_block_size = array<i32: 256, 1, 1>} {
  %pad = ub.poison : f16
  %c0 = arith.constant 0 : index
  %block_id_x = gpu.block_id x
  %block_id_y = gpu.block_id y
  %block_id_z = gpu.block_id z
  %seq_off = affine.apply affine_map<()[s0] -> (s0 * 16)>()[%block_id_y]
  %hid_off = affine.apply affine_map<()[s0] -> (s0 * 8)>()[%block_id_z]
  %vec = vector.transfer_read %arg0[%c0, %seq_off, %block_id_x, %hid_off], %pad
    {in_bounds = [true, true, true, true]}
    : memref<1x1024x24x64xf16>, vector<1x16x1x8xf16>
  %transposed = vector.transpose %vec, [0, 2, 1, 3]
    : vector<1x16x1x8xf16> to vector<1x1x16x8xf16>
  vector.transfer_write %transposed, %arg1[%c0, %block_id_x, %seq_off, %hid_off]
    {in_bounds = [true, true, true, true]}
    : vector<1x1x16x8xf16>, memref<1x24x1024x64xf16>
  gpu.return
}

// The vector.transpose is folded into the transfer_read via
// CombineTransferReadOpTranspose, giving the read a mid-vector permutation map
// (d0, d1, d2, d3) -> (d0, d2, d1, d3). An nd block load can only realize an
// innermost-two-dims transpose, so the read falls back to the scattered path.
// The identity-map write cannot use a block store either: its 16x8 f16 tile is
// narrower than the 16-element block width the 2D block store requires.
// CHECK-LABEL: @transpose_1x1024x24x64
// CHECK-DAG: %[[C1536:.+]] = arith.constant 1536 : index
// CHECK-DAG: %[[C64:.+]] = arith.constant 64 : index
// CHECK-DAG: %[[C65536:.+]] = arith.constant 65536 : index

// Read from memref<1x1024x24x64xf16>, strides [1572864, 1536, 64, 1].
// Scalar base offset: seq_off * 1536 (original dim1 stride),
//                    block_id_x * 64  (original dim2 stride).
// CHECK:     arith.muli %{{.+}}, %[[C1536]] : index
// CHECK:     arith.muli %block_id_x, %[[C64]] : index
// CHECK:     xegpu.load {{.*}} -> vector<1x1x16x8xf16>

// Write to memref<1x24x1024x64xf16>, strides [1572864, 65536, 64, 1].
// Scalar base offset: block_id_x * 65536 (original dim1 stride),
//                    seq_off * 64        (original dim2 stride).
// CHECK:     arith.muli %block_id_x, %[[C65536]] : index
// CHECK:     arith.muli %{{.+}}, %[[C64]] : index
// CHECK:     xegpu.store {{.*}}
}

// -----
gpu.module @xevm_module {
gpu.func @no_load_masked(%source : memref<4xf32>,
    %offset : index, %mask : vector<4xi1>) -> vector<4xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.mask %mask {
    vector.transfer_read %source[%offset], %c0
      : memref<4xf32>, vector<4xf32>
  } : vector<4xi1> -> vector<4xf32>
  gpu.return %0 : vector<4xf32>
}

// CHECK-LABEL:  @no_load_masked(
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// A mask that only disables out-of-bounds lanes asks for what the boundary check
// of an nd block load does on its own, so it is dropped. Without block-load
// support the read has no other lowering that takes a mask yet.
gpu.module @xevm_module {
gpu.func @load_masked_out_of_bounds(%source: memref<64x?xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  %dim = memref.dim %source, %c1 : memref<64x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %c8, %rem : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x?xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_masked_out_of_bounds(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<64x?xf32>, %[[I:.+]]: index, %[[J:.+]]: index
// LOAD-ND-NOT:    vector.mask
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<8x16xf32>{{$}}
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[I]], %[[J]]]{{.*}}-> vector<8x16xf32>
// LOAD-ND:        return %[[VEC]]

// LOAD-GATHER-LABEL:  @load_masked_out_of_bounds(
// LOAD-GATHER:        vector.mask
// LOAD-GATHER:          vector.transfer_read
}

// -----
// The tile of a tiled loop, read at index 0 of a subview sized by the tile, with
// a mask of the same sizes.
gpu.module @xevm_module {
gpu.func @load_masked_tile(%source: memref<?x?xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f32
  %d0 = memref.dim %source, %c0 : memref<?x?xf32>
  %d1 = memref.dim %source, %c1 : memref<?x?xf32>
  %sz0 = affine.min affine_map<(d0)[s0] -> (8, s0 - d0)>(%i)[%d0]
  %sz1 = affine.min affine_map<(d0)[s0] -> (16, s0 - d0)>(%j)[%d1]
  %tile = memref.subview %source[%i, %j] [%sz0, %sz1] [1, 1]
    : memref<?x?xf32> to memref<?x?xf32, strided<[?, 1], offset: ?>>
  %mask = vector.create_mask %sz0, %sz1 : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %tile[%c0, %c0], %cst {in_bounds = [true, true]}
      : memref<?x?xf32, strided<[?, 1], offset: ?>>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_masked_tile(
// LOAD-ND:        %[[TILE:.+]] = memref.subview
// LOAD-ND-NOT:    vector.mask
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[TILE]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<8x16xf32>{{$}}
// LOAD-ND:        xegpu.load_nd %[[DESC]]{{.*}}-> vector<8x16xf32>

// LOAD-GATHER-LABEL:  @load_masked_tile(
// LOAD-GATHER:        vector.mask
// LOAD-GATHER:          vector.transfer_read
}

// -----
// The mask of a transposing read has the dimensions in memref order, not in
// vector order: the 16 columns of the vector read the outer memref dimension,
// the one that can run out of bounds, so its bound is the first size of the
// mask.
gpu.module @xevm_module {
gpu.func @load_masked_transposed(%source: memref<?x64xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  %dim = memref.dim %source, %c0 : memref<?x64xf32>
  %rem = arith.subi %dim, %i : index
  %mask = vector.create_mask %rem, %c8 : vector<16x8xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst
      {permutation_map = affine_map<(d0, d1) -> (d1, d0)>,
       in_bounds = [true, true]} : memref<?x64xf32>, vector<8x16xf32>
  } : vector<16x8xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// LOAD-ND-LABEL:  @load_masked_transposed(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<?x64xf32>, %[[I:.+]]: index, %[[J:.+]]: index
// LOAD-ND-NOT:    vector.mask
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<16x8xf32>{{$}}
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[I]], %[[J]]]{{.*}}-> vector<16x8xf32>
// LOAD-ND:        %[[TR:.+]] = vector.transpose %[[VEC]], [1, 0] : vector<16x8xf32> to vector<8x16xf32>
// LOAD-ND:        return %[[TR]]

// LOAD-GATHER-LABEL:  @load_masked_transposed(
// LOAD-GATHER:        vector.mask
}

// -----
// Read in vector order, the mask of the previous test keeps fewer rows than
// may be in bounds, so the transposing read is taken over a view of those rows.
gpu.module @xevm_module {
gpu.func @load_masked_transposed_rows(%source: memref<?x?xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %dim = memref.dim %source, %c1 : memref<?x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %rem, %c16 : vector<16x8xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst
      {permutation_map = affine_map<(d0, d1) -> (d1, d0)>,
       in_bounds = [true, true]} : memref<?x?xf32>, vector<8x16xf32>
  } : vector<16x8xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @load_masked_transposed_rows(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?xf32>, %[[I:.+]]: index, %[[J:.+]]: index
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      %[[VIEW:.+]] = memref.subview %[[SRC]][%{{.+}}, 0] [%{{.+}}, %{{.+}}] [1, 1]
// LOAD-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// LOAD-ND-SAME:   -> !xegpu.tensor_desc<16x8xf32
// LOAD-ND:      %[[VEC:.+]] = xegpu.load_nd %[[DESC]][0, %[[J]]]
// LOAD-ND:      vector.transpose %[[VEC]], [1, 0] : vector<16x8xf32> to vector<8x16xf32>
// LOAD-GATHER:  vector.mask
}

// -----
// The mask keeps fewer rows than are in bounds, so the read is taken over a
// view of those rows, whose boundary check stops where the mask does.
gpu.module @xevm_module {
gpu.func @load_masked_in_bounds_rows(%source: memref<64x64xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %mask = vector.create_mask %c4, %c16 : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x64xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @load_masked_in_bounds_rows(
// CHECK-SAME:   %[[SRC:.+]]: memref<64x64xf32>, %[[I:.+]]: index, %[[J:.+]]: index
// LOAD-ND-DAG:  %[[C0:.+]] = arith.constant 0 : index
// LOAD-ND-DAG:  %[[C4:.+]] = arith.constant 4 : index
// LOAD-ND-DAG:  %[[C64:.+]] = arith.constant 64 : index
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      %[[LO:.+]] = arith.maxsi %[[I]], %[[C0]] : index
// LOAD-ND:      %[[OFF:.+]] = arith.minsi %[[LO]], %[[C64]] : index
// LOAD-ND:      %[[LEFT:.+]] = arith.subi %[[C64]], %[[OFF]] : index
// LOAD-ND:      %[[R:.+]] = arith.minsi %[[LEFT]], %[[C4]] : index
// LOAD-ND:      %[[VIEW:.+]] = memref.subview %[[SRC]][%[[OFF]], 0] [%[[R]], 64] [1, 1]
// LOAD-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// LOAD-ND:      xegpu.load_nd %[[DESC]][0, %[[J]]] {{.*}} -> vector<8x16xf32>
// LOAD-GATHER:  vector.mask
}

// -----
// A mask of a group's rows: the group ends before the memref does, so the mask
// keeps rows that are in bounds out. The read is taken over a view of the
// group's rows, clamped as create_mask clamps its sizes, and to the rows left.
gpu.module @xevm_module {
gpu.func @load_masked_group_rows(%source: memref<?x128xf16>,
    %start: index, %k: index, %rows: index) -> vector<32x64xf16> {
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.0 : f16
  %mask = vector.create_mask %rows, %c64 : vector<32x64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%start, %k], %cst {in_bounds = [true, true]}
      : memref<?x128xf16>, vector<32x64xf16>
  } : vector<32x64xi1> -> vector<32x64xf16>
  gpu.return %0 : vector<32x64xf16>
}

// CHECK-LABEL:  @load_masked_group_rows(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x128xf16>, %[[START:.+]]: index, %[[K:.+]]: index, %[[ROWS:.+]]: index
// LOAD-ND-DAG:  %[[C0:.+]] = arith.constant 0 : index
// LOAD-ND-DAG:  %[[C32:.+]] = arith.constant 32 : index
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      %[[DIM:.+]] = memref.dim %[[SRC]], %[[C0]]
// LOAD-ND:      %[[RLO:.+]] = arith.maxsi %[[ROWS]], %[[C0]] : index
// LOAD-ND:      %[[RHI:.+]] = arith.minsi %[[RLO]], %[[C32]] : index
// LOAD-ND:      %[[LO:.+]] = arith.maxsi %[[START]], %[[C0]] : index
// LOAD-ND:      %[[OFF:.+]] = arith.minsi %[[LO]], %[[DIM]] : index
// LOAD-ND:      %[[LEFT:.+]] = arith.subi %[[DIM]], %[[OFF]] : index
// LOAD-ND:      %[[R:.+]] = arith.minsi %[[RHI]], %[[LEFT]] : index
// LOAD-ND:      %[[VIEW:.+]] = memref.subview %[[SRC]][%[[OFF]], 0] [%[[R]], 128] [1, 1]
// LOAD-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// LOAD-ND-SAME:   -> !xegpu.tensor_desc<32x64xf16
// LOAD-ND:      xegpu.load_nd %[[DESC]][0, %[[K]]] {{.*}} -> vector<32x64xf16>
// LOAD-GATHER:  vector.mask
}

// -----
// Shared local memory has no nd block access, so the source is not narrowed to
// the rows the mask keeps.
gpu.module @xevm_module {
gpu.func @no_load_masked_in_bounds_rows_slm(%source: memref<64x64xf32, 3>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %mask = vector.create_mask %c4, %c16 : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x64xf32, 3>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_in_bounds_rows_slm(
// CHECK-SAME:   %[[SRC:.+]]: memref<64x64xf32, 3>, %[[I:.+]]: index, %[[J:.+]]: index
// CHECK-NOT:    memref.subview
// CHECK:        vector.mask
// CHECK-SAME:   vector.transfer_read %[[SRC]][%[[I]], %[[J]]]
}

// -----
// A masked read of a 0D memref has no rows to narrow and is left as is.
gpu.module @xevm_module {
gpu.func @no_load_masked_0d_memref(%source: memref<f32>,
    %n: index) -> vector<4xf32> {
  %cst = arith.constant 0.0 : f32
  %mask = vector.create_mask %n : vector<1xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[], %cst
      {permutation_map = affine_map<() -> (0)>, in_bounds = [true]}
      : memref<f32>, vector<4xf32>
  } : vector<1xi1> -> vector<4xf32>
  gpu.return %0 : vector<4xf32>
}

// CHECK-LABEL:  @no_load_masked_0d_memref(
// CHECK-SAME:   %[[SRC:.+]]: memref<f32>
// CHECK:        vector.mask
// CHECK-SAME:   vector.transfer_read %[[SRC]][]
}

// -----
// A mask keeping fewer columns than are in bounds is kept: narrowing the
// columns could take the surface below the width a block load needs.
gpu.module @xevm_module {
gpu.func @no_load_masked_in_bounds_columns(%source: memref<64x64xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  %mask = vector.create_mask %c8, %c4 : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x64xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_in_bounds_columns(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// A tile tail mask: each dim keeps min(tile size, elements left), which is
// every in-bounds element of the tile, as the boundary check keeps.
gpu.module @xevm_module {
gpu.func @load_masked_tile_tail(%source: memref<?x?xf16>,
    %i: index, %j: index) -> vector<64x64xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f16
  %rows = memref.dim %source, %c0 : memref<?x?xf16>
  %cols = memref.dim %source, %c1 : memref<?x?xf16>
  %m = affine.min affine_map<(d0)[s0] -> (64, s0 - d0)>(%i)[%rows]
  %n = affine.min affine_map<(d0)[s0] -> (64, s0 - d0)>(%j)[%cols]
  %mask = vector.create_mask %m, %n : vector<64x64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<?x?xf16>, vector<64x64xf16>
  } : vector<64x64xi1> -> vector<64x64xf16>
  gpu.return %0 : vector<64x64xf16>
}

// CHECK-LABEL:  @load_masked_tile_tail(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?xf16>, %[[I:.+]]: index, %[[J:.+]]: index
// LOAD-ND-NOT:  vector.mask
// LOAD-ND-NOT:  memref.subview
// LOAD-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// LOAD-ND:      xegpu.load_nd %[[DESC]][%[[I]], %[[J]]] {{.*}} -> vector<64x64xf16>
// LOAD-GATHER:  vector.mask
}

// -----
// The masked-off lanes take the padding, which an nd load fills with zero.
gpu.module @xevm_module {
gpu.func @no_load_masked_non_zero_pad(%source: memref<64x?xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 1.0 : f32
  %dim = memref.dim %source, %c1 : memref<64x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %c8, %rem : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x?xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_non_zero_pad(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// An nd load fills with +0.0, not -0.0.
gpu.module @xevm_module {
gpu.func @no_load_masked_neg_zero_pad(%source: memref<64x?xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant -0.0 : f32
  %dim = memref.dim %source, %c1 : memref<64x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %c8, %rem : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x?xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_neg_zero_pad(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// The masked-off lanes take the passthru, which an nd load fills with zero.
gpu.module @xevm_module {
gpu.func @no_load_masked_passthru(%source: memref<64x?xf32>,
    %i: index, %j: index, %pt: vector<8x16xf32>) -> vector<8x16xf32> {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  %dim = memref.dim %source, %c1 : memref<64x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %c8, %rem : vector<8x16xi1>
  %0 = vector.mask %mask, %pt {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x?xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_passthru(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// A masked read from SLM has no lowering that takes the mask yet.
gpu.module @xevm_module {
gpu.func @no_load_masked_addrspace3(%source: memref<64x64xf32, 3>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %mask = vector.create_mask %c8, %c16 : vector<8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<64x64xf32, 3>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_addrspace3(
// CHECK-NOT:    xegpu.load_matrix
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// A masked 1D read gets the leading unit dimension of an nd block load, and a
// mask that only disables out-of-bounds lanes is then dropped like a 2D one.
gpu.module @xevm_module {
gpu.func @load_masked_1D_vector(%source: memref<8x?xf32>,
    %i: index, %j: index, %source_i4: memref<16x128xi4>, %active_i4: index)
    -> (vector<16xf32>, vector<32xi4>) {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f32
  %dim = memref.dim %source, %c1 : memref<8x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %rem : vector<16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true]}
      : memref<8x?xf32>, vector<16xf32>
  } : vector<16xi1> -> vector<16xf32>
  %pad_i4 = arith.constant 0 : i4
  %mask_i4 = vector.create_mask %active_i4 : vector<32xi1>
  %1 = vector.mask %mask_i4 {
    vector.transfer_read %source_i4[%i, %j], %pad_i4 {in_bounds = [true]}
      : memref<16x128xi4>, vector<32xi4>
  } : vector<32xi1> -> vector<32xi4>
  gpu.return %0, %1 : vector<16xf32>, vector<32xi4>
}

// LOAD-ND-LABEL:  @load_masked_1D_vector(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<8x?xf32>, %[[I:[a-zA-Z0-9_]+]]: index, %[[J:[a-zA-Z0-9_]+]]: index
// LOAD-ND-NOT:    vector.mask
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x16xf32>{{$}}
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[I]], %[[J]]]{{.*}}-> vector<1x16xf32>
// LOAD-ND:        %[[RES:.+]] = vector.shape_cast %[[VEC]] : vector<1x16xf32> to vector<16xf32>
// A masked i4 row stays as it is: the 1D block read has no boundary check
// that could stand in for the mask.
// LOAD-ND:        vector.mask
// LOAD-ND:          vector.transfer_read {{.*}} : memref<16x128xi4>, vector<32xi4>
// LOAD-ND:        return %[[RES]]

// LOAD-GATHER-LABEL:  @load_masked_1D_vector(
// LOAD-GATHER:        vector.mask
// LOAD-GATHER:          vector.transfer_read {{.*}} : memref<8x?xf32>, vector<16xf32>
// LOAD-GATHER:        vector.mask
// LOAD-GATHER:          vector.transfer_read {{.*}} : memref<16x128xi4>, vector<32xi4>
}

// -----
// A masked broadcast read keeps the mask on the smaller read of the data, which
// the mask already fits: it has no dimension for the broadcast result.
gpu.module @xevm_module {
gpu.func @load_masked_broadcast(%source: memref<256x32x?xf16>,
    %e: index, %g: index, %n: index) -> vector<64x64xf16> {
  %c2 = arith.constant 2 : index
  %cst = arith.constant 0.0 : f16
  %dim = memref.dim %source, %c2 : memref<256x32x?xf16>
  %rem = arith.subi %dim, %n : index
  %mask = vector.create_mask %rem : vector<64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%e, %g, %n], %cst
      {permutation_map = affine_map<(d0, d1, d2) -> (d2, 0)>,
      in_bounds = [true, true]} : memref<256x32x?xf16>, vector<64x64xf16>
  } : vector<64xi1> -> vector<64x64xf16>
  gpu.return %0 : vector<64x64xf16>
}

// LOAD-ND-LABEL:  @load_masked_broadcast(
// LOAD-ND-SAME:   %[[SRC:.+]]: memref<256x32x?xf16>,
// LOAD-ND-SAME:   %[[E:.+]]: index, %[[G:.+]]: index, %[[N:.+]]: index
// LOAD-ND-NOT:    vector.mask
// LOAD-ND:        %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[E]], 0, 0]
// LOAD-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]]
// LOAD-ND-SAME:     -> !xegpu.tensor_desc<1x64xf16>{{$}}
// LOAD-ND:        %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[G]], %[[N]]]{{.*}}-> vector<1x64xf16>
// LOAD-ND:        %[[TRANS:.+]] = vector.transpose %[[VEC]], [1, 0] : vector<1x64xf16> to vector<64x1xf16>
// LOAD-ND:        %[[BCAST:.+]] = vector.broadcast %[[TRANS]] : vector<64x1xf16> to vector<64x64xf16>
// LOAD-ND:        return %[[BCAST]]

// LOAD-GATHER-LABEL:  @load_masked_broadcast(
// LOAD-GATHER:        %[[MASK:.+]] = vector.create_mask {{.*}} : vector<64xi1>
// LOAD-GATHER:        %[[READ:.+]] = vector.mask %[[MASK]] {
// LOAD-GATHER-SAME:     vector.transfer_read {{.*}} : memref<256x32x?xf16>, vector<64xf16>
// LOAD-GATHER:        %[[CAST:.+]] = vector.shape_cast %[[READ]] : vector<64xf16> to vector<1x64xf16>
// LOAD-GATHER:        %[[TRANS:.+]] = vector.transpose %[[CAST]], [1, 0] : vector<1x64xf16> to vector<64x1xf16>
// LOAD-GATHER:        vector.broadcast %[[TRANS]] : vector<64x1xf16> to vector<64x64xf16>
}

// -----
// An all-broadcast map reads a single element, and its single-element mask fits
// that read too. The masked one-element read has no lowering yet.
gpu.module @xevm_module {
gpu.func @load_masked_all_broadcast(%source: memref<32x?xf16>,
    %i: index, %j: index) -> vector<8x16xf16> {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f16
  %dim = memref.dim %source, %c1 : memref<32x?xf16>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %rem : vector<1xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst
      {permutation_map = affine_map<(d0, d1) -> (0, 0)>,
      in_bounds = [true, true]} : memref<32x?xf16>, vector<8x16xf16>
  } : vector<1xi1> -> vector<8x16xf16>
  gpu.return %0 : vector<8x16xf16>
}

// CHECK-LABEL:  @load_masked_all_broadcast(
// CHECK:        %[[MASK:.+]] = vector.create_mask {{.*}} : vector<1xi1>
// CHECK:        %[[READ:.+]] = vector.mask %[[MASK]] {
// CHECK-SAME:     vector.transfer_read {{.*}} : memref<32x?xf16>, vector<1xf16>
// CHECK:        vector.broadcast %[[READ]] : vector<1xf16> to vector<8x16xf16>
}

// -----
// A high-D descriptor's surface stacks the planes, so the boundary check would
// read rows of plane 1 here instead of padding: the mask is kept.
gpu.module @xevm_module {
gpu.func @no_load_masked_high_dim_row_tail(%source: memref<2x12x16xf32>)
    -> vector<1x8x16xf32> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1, 4, 16] : vector<1x8x16xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%c0, %c8, %c0], %cst
      {in_bounds = [true, true, true]}
      : memref<2x12x16xf32>, vector<1x8x16xf32>
  } : vector<1x8x16xi1> -> vector<1x8x16xf32>
  gpu.return %0 : vector<1x8x16xf32>
}

// CHECK-LABEL:  @no_load_masked_high_dim_row_tail(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// A read from a column-major memref becomes a transposing read of its row-major
// memref.transpose view: an nd block load of the tile in memory order followed
// by a vector.transpose.
gpu.module @xevm_module {
gpu.func @load_column_major(%source: memref<?x?xf16, strided<[1, ?]>>,
    %i: index, %j: index) -> vector<32x256xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%i, %j], %c0 {in_bounds = [true, true]}
    : memref<?x?xf16, strided<[1, ?]>>, vector<32x256xf16>
  gpu.return %0 : vector<32x256xf16>
}

// CHECK-LABEL:  @load_column_major(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?xf16, strided<[1, ?]>>,
// CHECK-SAME:   %[[I:.+]]: index, %[[J:.+]]: index
// CHECK:        %[[VIEW:.+]] = memref.transpose %[[SRC]] (d0, d1) -> (d1, d0)
// CHECK-SAME:     to memref<?x?xf16, strided<[?, 1]>>
// LOAD-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// LOAD-ND-SAME:   -> !xegpu.tensor_desc<256x32xf16
// LOAD-ND:      %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[J]], %[[I]]]{{.*}}-> vector<256x32xf16>
// LOAD-ND:      vector.transpose %[[VEC]], [1, 0] : vector<256x32xf16> to vector<32x256xf16>
// LOAD-GATHER:  xegpu.load {{.*}} -> vector<32x256xf16>
}

// -----
// A unit-row read from a column-major memref, e.g. a per-column scale.
gpu.module @xevm_module {
gpu.func @load_column_major_unit_dim(%source: memref<?x?xf16, strided<[1, ?]>>,
    %i: index, %j: index) -> vector<1x256xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%i, %j], %c0 {in_bounds = [true, true]}
    : memref<?x?xf16, strided<[1, ?]>>, vector<1x256xf16>
  gpu.return %0 : vector<1x256xf16>
}

// CHECK-LABEL:  @load_column_major_unit_dim(
// CHECK:        memref.transpose
// CHECK-NOT:    vector.transfer_read
// CHECK:        xegpu.load {{.*}} -> vector<1x256xf16>
}

// -----
gpu.module @xevm_module {
gpu.func @no_load_column_major_masked(%source: memref<?x?xf16, strided<[1, ?]>>,
    %i: index, %mask: vector<32x256xi1>) -> vector<32x256xf16> {
  %c0 = arith.constant 0.0 : f16
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %i], %c0
      : memref<?x?xf16, strided<[1, ?]>>, vector<32x256xf16>
  } : vector<32x256xi1> -> vector<32x256xf16>
  gpu.return %0 : vector<32x256xf16>
}

// CHECK-LABEL:  @no_load_column_major_masked(
// CHECK-NOT:    memref.transpose
// CHECK:        vector.mask
// CHECK:          vector.transfer_read
}

// -----
// A high-D read past a plane's rows takes the scattered path.
gpu.module @xevm_module {
gpu.func @no_load_nd_high_dim_row_tail(%source: memref<2x24x32xf16>)
    -> vector<1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%c0, %c16, %c0], %pad
    {in_bounds = [true, false, true]}
    : memref<2x24x32xf16>, vector<1x16x32xf16>
  gpu.return %0 : vector<1x16x32xf16>
}

// CHECK-LABEL:  @no_load_nd_high_dim_row_tail(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} -> vector<1x16x32xf16>
}

// -----
// The same for a batched column-major read.
gpu.module @xevm_module {
gpu.func @no_load_nd_column_major_high_dim_tail(
    %source: memref<2x32x24xf16, strided<[768, 1, 32]>>)
    -> vector<1x32x16xf16> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%c0, %c0, %c16], %pad
    {in_bounds = [true, true, false]}
    : memref<2x32x24xf16, strided<[768, 1, 32]>>, vector<1x32x16xf16>
  gpu.return %0 : vector<1x32x16xf16>
}

// CHECK-LABEL:  @no_load_nd_column_major_high_dim_tail(
// CHECK:        memref.transpose
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} -> vector<1x32x16xf16>
}

// -----
// A high-D read past a plane's columns still takes load_nd.
gpu.module @xevm_module {
gpu.func @load_nd_high_dim_column_tail(%source: memref<2x24x32xf16>)
    -> vector<1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%c0, %c0, %c16], %pad
    {in_bounds = [true, true, false]}
    : memref<2x24x32xf16>, vector<1x16x32xf16>
  gpu.return %0 : vector<1x16x32xf16>
}

// CHECK-LABEL:  @load_nd_high_dim_column_tail(
// LOAD-ND:      xegpu.load_nd {{.*}} -> vector<1x16x32xf16>
// LOAD-GATHER:  xegpu.load {{.*}} -> vector<1x16x32xf16>
}

// -----
// A high-D read past a leading dim takes the scattered path: [0, 2, 0, 0] lands
// on the stacked surface at the row where [1, 0, 0, 0] starts.
gpu.module @xevm_module {
gpu.func @no_load_nd_high_dim_batch_tail(%source: memref<2x2x24x32xf16>)
    -> vector<1x1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%c0, %c2, %c0, %c0], %pad
    {in_bounds = [true, false, true, true]}
    : memref<2x2x24x32xf16>, vector<1x1x16x32xf16>
  gpu.return %0 : vector<1x1x16x32xf16>
}

// CHECK-LABEL:  @no_load_nd_high_dim_batch_tail(
// CHECK-NOT:    xegpu.load_nd
// CHECK:        xegpu.load {{.*}} -> vector<1x1x16x32xf16>
}

// -----
// A start index may be negative, so the scattered mask also disables the lanes
// before the start of the dim, with an unsigned compare.
gpu.module @xevm_module {
gpu.func @load_gather_negative_start(%source: memref<2x24x32xf16>,
    %i: index) -> vector<1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%c0, %i, %c0], %pad
    {in_bounds = [true, false, true]}
    : memref<2x24x32xf16>, vector<1x16x32xf16>
  gpu.return %0 : vector<1x16x32xf16>
}

// CHECK-LABEL:  @load_gather_negative_start(
// CHECK-SAME:   %[[SRC:.+]]: memref<2x24x32xf16>, %[[I:.+]]: index
// CHECK-DAG:    %[[DIM:.+]] = arith.constant dense<24> : vector<16xindex>
// CHECK:        %[[I_V:.+]] = vector.broadcast %[[I]] : index to vector<16xindex>
// CHECK:        %[[IDX:.+]] = arith.addi %{{.+}}, %[[I_V]] : vector<16xindex>
// CHECK:        %[[MASK:.+]] = arith.cmpi ult, %[[IDX]], %[[DIM]] : vector<16xindex>
// CHECK:        %[[MASK_C:.+]] = vector.shape_cast %[[MASK]] : vector<16xi1> to vector<1x16x1xi1>
// CHECK:        %[[MASK_B:.+]] = vector.broadcast %[[MASK_C]] : vector<1x16x1xi1> to vector<1x16x32xi1>
// CHECK:        %[[VEC:.+]] = xegpu.load {{.*}}, %[[MASK_B]] : i64, vector<1x16x32xindex>, vector<1x16x32xi1> -> vector<1x16x32xf16>
// CHECK:        arith.select %[[MASK_B]], %[[VEC]], %{{.+}} : vector<1x16x32xi1>, vector<1x16x32xf16>
}

// -----
// A masked read from a column-major memref keeps its mask on the read of the
// row-major view, with the mask dims swapped to the view's memref order. This
// mask disables only the rows past the end, so it is then dropped.
gpu.module @xevm_module {
gpu.func @load_masked_column_major(
    %source: memref<48x512xf16, strided<[1, 48]>>, %j: index)
    -> vector<32x256xf16> {
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.0 : f16
  %mask = vector.constant_mask [16, 256] : vector<32x256xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%c32, %j], %cst {in_bounds = [true, true]}
      : memref<48x512xf16, strided<[1, 48]>>, vector<32x256xf16>
  } : vector<32x256xi1> -> vector<32x256xf16>
  gpu.return %0 : vector<32x256xf16>
}

// CHECK-LABEL:  @load_masked_column_major(
// CHECK-SAME:   %[[SRC:.+]]: memref<48x512xf16, strided<[1, 48]>>, %[[J:.+]]: index
// CHECK:        %[[VIEW:.+]] = memref.transpose %[[SRC]] (d0, d1) -> (d1, d0)
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// LOAD-ND-SAME:   -> !xegpu.tensor_desc<256x32xf16
// LOAD-ND:      %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[J]], 32]{{.*}}-> vector<256x32xf16>
// LOAD-ND:      vector.transpose %[[VEC]], [1, 0] : vector<256x32xf16> to vector<32x256xf16>
// LOAD-GATHER:  vector.create_mask {{.*}} : vector<256x32xi1>
// LOAD-GATHER:  vector.mask
}

// -----
// The mask dims swap with the memref dims they cover. Proving this mask drops
// only out-of-bounds lanes needs dim(view, 1) == dim(source, 0), which
// ValueBounds does not derive through memref.transpose, so it is kept.
gpu.module @xevm_module {
gpu.func @no_load_masked_column_major_dynamic(
    %source: memref<?x?xf16, strided<[1, ?]>>, %i: index, %j: index)
    -> vector<32x256xf16> {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %cst = arith.constant 0.0 : f16
  %dim = memref.dim %source, %c0 : memref<?x?xf16, strided<[1, ?]>>
  %rows = arith.subi %dim, %i : index
  %mask = vector.create_mask %rows, %c256 : vector<32x256xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true, true]}
      : memref<?x?xf16, strided<[1, ?]>>, vector<32x256xf16>
  } : vector<32x256xi1> -> vector<32x256xf16>
  gpu.return %0 : vector<32x256xf16>
}

// CHECK-LABEL:  @no_load_masked_column_major_dynamic(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?xf16, strided<[1, ?]>>, %[[I:.+]]: index, %[[J:.+]]: index
// CHECK-DAG:    %[[C256:.+]] = arith.constant 256 : index
// CHECK:        %[[ROWS:.+]] = arith.subi %{{.+}}, %[[I]] : index
// CHECK:        %[[VIEW:.+]] = memref.transpose %[[SRC]] (d0, d1) -> (d1, d0)
// CHECK:        %[[MASK:.+]] = vector.create_mask %[[C256]], %[[ROWS]] : vector<256x32xi1>
// CHECK:        vector.mask %[[MASK]] {
// CHECK:          vector.transfer_read %[[VIEW]][%[[J]], %[[I]]]
// CHECK-SAME:       permutation_map = #{{.+}}
// CHECK-NOT:    xegpu.load_nd
}

// -----
// A zero passthru matches the zero an nd load fills masked elements with, so
// the mask is dropped. The padding is then unused, as every lane the mask keeps
// is in bounds.
gpu.module @xevm_module {
gpu.func @load_masked_zero_passthru(%source: memref<64x?xf32>,
    %i: index, %j: index) -> vector<8x16xf32> {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %pad = arith.constant 1.0 : f32
  %pt = arith.constant dense<0.0> : vector<8x16xf32>
  %dim = memref.dim %source, %c1 : memref<64x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %c8, %rem : vector<8x16xi1>
  %0 = vector.mask %mask, %pt {
    vector.transfer_read %source[%i, %j], %pad {in_bounds = [true, true]}
      : memref<64x?xf32>, vector<8x16xf32>
  } : vector<8x16xi1> -> vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

// CHECK-LABEL:  @load_masked_zero_passthru(
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      xegpu.load_nd {{.*}} -> vector<8x16xf32>
// LOAD-GATHER:  vector.mask %{{.+}}, %{{.+}} {
}

// -----
// A masked 1D read with a zero passthru keeps it on the <1xN> read.
gpu.module @xevm_module {
gpu.func @load_masked_1D_zero_passthru(%source: memref<8x?xf32>,
    %i: index, %j: index) -> vector<16xf32> {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f32
  %pt = arith.constant dense<0.0> : vector<16xf32>
  %dim = memref.dim %source, %c1 : memref<8x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %rem : vector<16xi1>
  %0 = vector.mask %mask, %pt {
    vector.transfer_read %source[%i, %j], %cst {in_bounds = [true]}
      : memref<8x?xf32>, vector<16xf32>
  } : vector<16xi1> -> vector<16xf32>
  gpu.return %0 : vector<16xf32>
}

// CHECK-LABEL:  @load_masked_1D_zero_passthru(
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      %[[VEC:.+]] = xegpu.load_nd {{.*}} -> vector<1x16xf32>
// LOAD-ND:      vector.shape_cast %[[VEC]] : vector<1x16xf32> to vector<16xf32>
// LOAD-GATHER:  vector.mask %{{.+}}, %{{.+}} {
}

// -----
// A masked broadcast read with a zero passthru: the smaller read of the data
// gets a zero passthru of its own type.
gpu.module @xevm_module {
gpu.func @load_masked_broadcast_zero_passthru(%source: memref<256x32x?xf16>,
    %e: index, %g: index, %n: index) -> vector<64x64xf16> {
  %c2 = arith.constant 2 : index
  %cst = arith.constant 0.0 : f16
  %pt = arith.constant dense<0.0> : vector<64x64xf16>
  %dim = memref.dim %source, %c2 : memref<256x32x?xf16>
  %rem = arith.subi %dim, %n : index
  %mask = vector.create_mask %rem : vector<64xi1>
  %0 = vector.mask %mask, %pt {
    vector.transfer_read %source[%e, %g, %n], %cst
      {permutation_map = affine_map<(d0, d1, d2) -> (d2, 0)>,
      in_bounds = [true, true]} : memref<256x32x?xf16>, vector<64x64xf16>
  } : vector<64xi1> -> vector<64x64xf16>
  gpu.return %0 : vector<64x64xf16>
}

// CHECK-LABEL:     @load_masked_broadcast_zero_passthru(
// LOAD-ND-NOT:     vector.mask
// LOAD-ND:         xegpu.load_nd {{.*}} -> vector<1x64xf16>
// LOAD-GATHER-DAG: %[[PT:.+]] = arith.constant dense<0.000000e+00> : vector<64xf16>
// LOAD-GATHER:     vector.mask %{{.+}}, %[[PT]] {
// LOAD-GATHER-SAME:  vector.transfer_read {{.*}} : memref<256x32x?xf16>, vector<64xf16>
}

// -----
// A masked column-major read keeps its zero passthru on the read of the
// row-major view, whose result type is the same.
gpu.module @xevm_module {
gpu.func @load_masked_column_major_zero_passthru(
    %source: memref<48x512xf16, strided<[1, 48]>>, %j: index)
    -> vector<32x256xf16> {
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.0 : f16
  %pt = arith.constant dense<0.0> : vector<32x256xf16>
  %mask = vector.constant_mask [16, 256] : vector<32x256xi1>
  %0 = vector.mask %mask, %pt {
    vector.transfer_read %source[%c32, %j], %cst {in_bounds = [true, true]}
      : memref<48x512xf16, strided<[1, 48]>>, vector<32x256xf16>
  } : vector<32x256xi1> -> vector<32x256xf16>
  gpu.return %0 : vector<32x256xf16>
}

// CHECK-LABEL:  @load_masked_column_major_zero_passthru(
// CHECK:        memref.transpose
// LOAD-ND-NOT:  vector.mask
// LOAD-ND:      %[[VEC:.+]] = xegpu.load_nd {{.*}} -> vector<256x32xf16>
// LOAD-ND:      vector.transpose %[[VEC]], [1, 0] : vector<256x32xf16> to vector<32x256xf16>
// LOAD-GATHER:  vector.mask %{{.+}}, %{{.+}} {
}
