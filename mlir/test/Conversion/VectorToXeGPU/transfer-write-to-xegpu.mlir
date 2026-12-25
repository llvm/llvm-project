// RUN: mlir-opt %s --xevm-attach-target='module=xevm_* O=3 chip=pvc' -convert-vector-to-xegpu -split-input-file | FileCheck %s --check-prefixes=STORE-ND,CHECK
// RUN: mlir-opt %s -convert-vector-to-xegpu -split-input-file | FileCheck %s --check-prefixes=STORE-SCATTER,CHECK

gpu.module @xevm_module {
gpu.func @store_1D_vector(%vec: vector<8xf32>,
    %source: memref<8x16x32xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset]
    {in_bounds = [true]}
    : vector<8xf32>, memref<8x16x32xf32>
  gpu.return
}

// CHECK-LABEL:  @store_1D_vector(
// CHECK-SAME:   %[[VEC:.+]]: vector<8xf32>,
// CHECK-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// CHECK-DAG:    %[[CST:.+]] = arith.constant dense<true> : vector<8xi1>
// CHECK-DAG:    %[[STEP:.+]] = vector.step
// CHECK    :    arith.muli {{.*}} : index
// CHECK    :    arith.addi {{.*}} : index
// CHECK-DAG:    %[[BCAST:.+]] = vector.broadcast {{.*}} : index to vector<8xindex>
// CHECK-DAG:    %[[IDX:.+]] = arith.addi %[[BCAST]], %{{.*}} : vector<8xindex>
// CHECK-DAG:    %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<8x16x32xf32> -> index
// CHECK-DAG:    %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:       xegpu.store %[[VEC]], %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : vector<8xf32>, i64, vector<8xindex>, vector<8xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @store_2D_vector(%vec: vector<8x16xf32>,
    %source: memref<8x16x32xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset]
    {in_bounds = [true, true]}
    : vector<8x16xf32>, memref<8x16x32xf32>
  gpu.return
}

// STORE-ND-LABEL: @store_2D_vector(
// STORE-ND-SAME:  %[[VEC:.+]]: vector<8x16xf32>,
// STORE-ND-SAME:  %[[SRC:.+]]: memref<8x16x32xf32>,
// STORE-ND-SAME:  %[[OFFSET:.+]]: index
// STORE-ND:       %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFFSET]], 0, 0] [1, 16, 32] [1, 1, 1] : memref<8x16x32xf32> to memref<16x32xf32, strided<[32, 1], offset: ?>>
// STORE-ND:       %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]] : memref<16x32xf32, strided<[32, 1], offset: ?>> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// STORE-ND:       xegpu.store_nd %[[VEC]], %[[DESC]][%[[OFFSET]], %[[OFFSET]]] : vector<8x16xf32>

// STORE-SCATTER-LABEL:  @store_2D_vector(
// STORE-SCATTER-SAME:   %[[VEC:.+]]: vector<8x16xf32>,
// STORE-SCATTER-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// STORE-SCATTER-SAME:   %[[OFFSET:.+]]: index
// STORE-SCATTER:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// STORE-SCATTER-COUNT2: %[[STEP:.+]] = vector.step
// STORE-SCATTER-COUNT2: vector.shape_cast {{.*}}
// STORE-SCATTER-COUNT2: vector.broadcast {{.*}} : vector<8x16xindex>
// STORE-SCATTER-DAG:    %[[BCAST2:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// STORE-SCATTER-DAG:    %[[IDX:.+]] = arith.addi %[[BCAST2]], {{.*}} : vector<8x16xindex>
// STORE-SCATTER-DAG:    %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<8x16x32xf32> -> index
// STORE-SCATTER-DAG:    %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// STORE-SCATTER:        xegpu.store %[[VEC]], %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : vector<8x16xf32>, i64, vector<8x16xindex>, vector<8x16xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @store_dynamic_source(%vec: vector<8x16xf32>,
    %source: memref<?x?x?xf32>, %i: index, %j: index, %k: index) {
  vector.transfer_write %vec, %source[%i, %j, %k]
    {in_bounds = [true, true]}
    : vector<8x16xf32>, memref<?x?x?xf32>
  gpu.return
}

// STORE-ND-LABEL: @store_dynamic_source(
// STORE-ND-SAME:  %[[VEC:.+]]: vector<8x16xf32>,
// STORE-ND-SAME:  %[[SRC:.+]]: memref<?x?x?xf32>,
// STORE-ND-SAME:  %[[OFF0:.+]]: index, %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// STORE-ND:       %{{.*}}, %{{.*}}, %[[SIZES:.+]]:3, %{{.+}}:3 = memref.extract_strided_metadata %[[SRC]]
// STORE-ND:       %[[COLLAPSED:.+]] = memref.subview %[[SRC]][%[[OFF0]], 0, 0] [1, %[[SIZES]]#1, %[[SIZES]]#2] [1, 1, 1] : memref<?x?x?xf32> to memref<?x?xf32, strided<[?, 1], offset: ?>>
// STORE-ND:       %[[DESC:.+]] = xegpu.create_nd_tdesc %[[COLLAPSED]] : memref<?x?xf32, strided<[?, 1], offset: ?>> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// STORE-ND:       xegpu.store_nd %[[VEC]], %[[DESC]][%[[OFF1]], %[[OFF2]]] : vector<8x16xf32>

// STORE-SCATTER-LABEL: @store_dynamic_source(
// STORE-SCATTER-SAME:  %[[VEC:.+]]: vector<8x16xf32>,
// STORE-SCATTER-SAME:  %[[SRC:.+]]: memref<?x?x?xf32>,
// STORE-SCATTER-DAG:   %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// STORE-SCATTER-DAG:   memref.extract_strided_metadata %[[SRC]] : memref<?x?x?xf32> -> memref<f32>, index, index, index, index, index, index, index
// STORE-SCATTER-COUNT2: %[[STEP:.+]] = vector.step
// STORE-SCATTER-COUNT2: vector.shape_cast {{.*}}
// STORE-SCATTER-COUNT2: vector.broadcast {{.*}} : vector<8x16xindex>
// STORE-SCATTER-DAG:   %[[BCAST2:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// STORE-SCATTER-DAG:   %[[IDX:.+]] = arith.addi %[[BCAST2]], {{.*}} : vector<8x16xindex>
// STORE-SCATTER-DAG:   %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<?x?x?xf32> -> index
// STORE-SCATTER-DAG:   %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// STORE-SCATTER:       xegpu.store %[[VEC]], %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : vector<8x16xf32>, i64, vector<8x16xindex>, vector<8x16xi1>
}

// -----
// Equal vector and memref rank: the whole memref stays the create_nd source.
gpu.module @xevm_module {
gpu.func @store_high_dim_dyn(%vec: vector<1x1x8x16xf16>, %source: memref<?x?x8x16xf16>,
    %i: index, %j: index, %k: index, %l: index) {
  vector.transfer_write %vec, %source[%i, %j, %k, %l]
    {in_bounds = [true, true, true, true]}
    : vector<1x1x8x16xf16>, memref<?x?x8x16xf16>
  gpu.return
}

// STORE-ND-LABEL: @store_high_dim_dyn(
// STORE-ND-SAME:  %[[VEC:.+]]: vector<1x1x8x16xf16>, %[[SRC:.+]]: memref<?x?x8x16xf16>,
// STORE-ND-SAME:  %[[OFF0:.+]]: index, %[[OFF1:.+]]: index, %[[OFF2:.+]]: index, %[[OFF3:.+]]: index
// STORE-ND-NOT:   memref.subview
// STORE-ND:       %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]] : memref<?x?x8x16xf16> -> !xegpu.tensor_desc<1x1x8x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
// STORE-ND:       xegpu.store_nd %[[VEC]], %[[DESC]][%[[OFF0]], %[[OFF1]], %[[OFF2]], %[[OFF3]]] : vector<1x1x8x16xf16>

// STORE-SCATTER-LABEL: @store_high_dim_dyn(
// STORE-SCATTER-SAME:  %[[VEC:.+]]: vector<1x1x8x16xf16>, %[[SRC:.+]]: memref<?x?x8x16xf16>
// STORE-SCATTER:       %[[CST:.+]] = arith.constant dense<true> : vector<1x1x8x16xi1>
// STORE-SCATTER:       memref.extract_strided_metadata %[[SRC]]
// STORE-SCATTER:       %[[PTR:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<?x?x8x16xf16> -> index
// STORE-SCATTER:       %[[PTR_I:.+]] = arith.index_cast %[[PTR]] : index to i64
// STORE-SCATTER:       xegpu.store %[[VEC]], %[[PTR_I]]{{\[}}%{{.+}}{{\]}}, %[[CST]] : vector<1x1x8x16xf16>, i64, vector<1x1x8x16xindex>, vector<1x1x8x16xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @store_out_of_bounds(%vec: vector<8x16xf32>,
    %source: memref<7x64xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset]
    {in_bounds = [false, true]}
    : vector<8x16xf32>, memref<7x64xf32>
  gpu.return
}

// STORE-ND-LABEL:   @store_out_of_bounds(
// STORE-ND-SAME:  %[[VEC:.+]]: vector<8x16xf32>,
// STORE-ND-SAME:  %[[SRC:.+]]: memref<7x64xf32>,
// STORE-ND-SAME:  %[[OFFSET:.+]]: index
// STORE-ND:       %[[DESC:.+]] = xegpu.create_nd_tdesc
// STORE-ND-SAME:    %[[SRC]]
// STORE-ND-SAME:    memref<7x64xf32> -> !xegpu.tensor_desc<8x16xf32>
// STORE-ND:       xegpu.store_nd %[[VEC]], %[[DESC]][%[[OFFSET]], %[[OFFSET]]] : vector<8x16xf32>

// Only the outer dimension is out of bounds, so its 1D mask is spread over the
// full vector shape.
// STORE-SCATTER-LABEL:  @store_out_of_bounds(
// STORE-SCATTER:   %[[CMP:.+]] = arith.cmpi ult, {{.*}} : vector<8xindex>
// STORE-SCATTER:   %[[CAST:.+]] = vector.shape_cast %[[CMP]] : vector<8xi1> to vector<8x1xi1>
// STORE-SCATTER:   %[[MASK:.+]] = vector.broadcast %[[CAST]] : vector<8x1xi1> to vector<8x16xi1>
// STORE-SCATTER:   xegpu.store {{.*}}, %[[MASK]] : vector<8x16xf32>, i64, vector<8x16xindex>, vector<8x16xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @store_transposed(%vec: vector<8x16xf32>,
    %source: memref<32x64xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset]
    {permutation_map = affine_map<(d0, d1) -> (d1, d0)>,
    in_bounds = [true, true]}
    : vector<8x16xf32>, memref<32x64xf32>
  gpu.return
}

// An nd block store cannot transpose, so a transposed write lowers through the
// scattered path identically on both the target and non-target runs.
// CHECK-LABEL:  @store_transposed(
// CHECK-SAME:   %[[VEC:.+]]: vector<8x16xf32>,
// CHECK-SAME:   %[[SRC:.+]]: memref<32x64xf32>,
// CHECK-SAME:   %[[OFFSET:.+]]: index
// CHECK:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16xi1>
// CHECK     :   %[[STEP:.+]] = vector.step
// CHECK     :   vector.shape_cast {{.*}}
// CHECK     :   vector.broadcast {{.*}} : vector<8x16xindex>
// CHECK-DAG:    %[[BCAST2:.+]] = vector.broadcast {{.*}} : index to vector<8x16xindex>
// CHECK-DAG:    %[[IDX:.+]] = arith.addi %[[BCAST2]], {{.*}} : vector<8x16xindex>
// CHECK-DAG:    %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<32x64xf32> -> index
// CHECK-DAG:    %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        xegpu.store %[[VEC]], %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : vector<8x16xf32>, i64, vector<8x16xindex>, vector<8x16xi1>
}

// -----
// A high-dim transposed write cannot use an nd block store (no transpose
// support), so it lowers through the scattered path on both runs.
gpu.module @xevm_module {
gpu.func @store_high_dim_transposed(%vec: vector<8x16x4xf32>,
    %source: memref<16x32x64xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset]
    {permutation_map = affine_map<(d0, d1, d2) -> (d0, d2, d1)>,
    in_bounds = [true, true, true]}
    : vector<8x16x4xf32>, memref<16x32x64xf32>
  gpu.return
}

// CHECK-LABEL:  @store_high_dim_transposed(
// CHECK:        xegpu.store {{.*}} : vector<8x16x4xf32>, i64, vector<8x16x4xindex>, vector<8x16x4xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @store_high_dim_vector(%vec: vector<8x16x32xf32>,
    %source: memref<16x32x64xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset]
    {in_bounds = [true, true, true]}
    : vector<8x16x32xf32>, memref<16x32x64xf32>
  gpu.return
}

// STORE-ND-LABEL:  @store_high_dim_vector(
// STORE-ND-SAME:   %[[VEC:.+]]: vector<8x16x32xf32>,
// STORE-ND-SAME:   %[[SRC:.+]]: memref<16x32x64xf32>
// STORE-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]] : memref<16x32x64xf32>
// STORE-ND-SAME:     -> !xegpu.tensor_desc<8x16x32xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
// STORE-ND:        xegpu.store_nd %[[VEC]], %[[DESC]]
// STORE-ND-SAME:     : vector<8x16x32xf32>, !xegpu.tensor_desc<8x16x32xf32

// STORE-SCATTER-LABEL:  @store_high_dim_vector(
// STORE-SCATTER-SAME:   %[[VEC:.+]]: vector<8x16x32xf32>,
// STORE-SCATTER-SAME:   %[[SRC:.+]]: memref<16x32x64xf32>
// STORE-SCATTER:        %[[CST:.+]] = arith.constant dense<true> : vector<8x16x32xi1>
// STORE-SCATTER:        %[[CST_0:.+]] = arith.constant dense<64> : vector<16xindex>
// STORE-SCATTER:        %[[CST_1:.+]] = arith.constant dense<2048> : vector<8xindex>
// STORE-SCATTER:        %[[C2048:.+]] = arith.constant 2048 : index
// STORE-SCATTER:        %[[C64:.+]] = arith.constant 64 : index
// STORE-SCATTER-COUNT3: vector.step
// STORE-SCATTER-COUNT3: vector.shape_cast
// STORE-SCATTER-COUNT3: vector.broadcast {{.*}} : vector<8x16x32xindex>
// STORE-SCATTER-COUNT2: arith.addi {{.*}} : vector<8x16x32xindex>
// STORE-SCATTER:        %[[BCASTOFF:.+]] = vector.broadcast {{.*}} : index to vector<8x16x32xindex>
// STORE-SCATTER:        %[[IDX:.+]] = arith.addi %[[BCASTOFF]], {{.*}} : vector<8x16x32xindex>
// STORE-SCATTER:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<16x32x64xf32> -> index
// STORE-SCATTER:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// STORE-SCATTER:        xegpu.store %[[VEC]], %[[COLLAPSE_I]][%[[IDX]]], %[[CST]] : vector<8x16x32xf32>, i64, vector<8x16x32xindex>, vector<8x16x32xi1>
}

// -----
// The unit innermost dimension leaves a 16x1 f16 tile to transfer, and a 2D
// block store needs a block width that is a multiple of 16 f16 elements. The
// tile is strided in memory - its 16 rows are 1024 elements apart - so it is
// not a contiguous run either, and the write must use the scattered path rather
// than a block store whose shape no hardware instruction can provide.
gpu.module @xevm_module {
gpu.func @store_high_dim_unsupported_block_width(%vec: vector<1x8x16x1xf16>,
    %source: memref<1x24x1024x1024xf16>, %offset: index) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %source[%c0, %offset, %offset, %c0]
    {in_bounds = [true, true, true, true]}
    : vector<1x8x16x1xf16>, memref<1x24x1024x1024xf16>
  gpu.return
}

// CHECK-LABEL:  @store_high_dim_unsupported_block_width(
// CHECK-SAME:   %[[VEC:.+]]: vector<1x8x16x1xf16>,
// CHECK-SAME:   %[[SRC:.+]]: memref<1x24x1024x1024xf16>
// CHECK-NOT:    xegpu.create_nd_tdesc
// CHECK-NOT:    xegpu.store_nd
// CHECK:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<1x24x1024x1024xf16> -> index
// CHECK:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        xegpu.store %[[VEC]], %[[COLLAPSE_I]][%{{.+}}], %{{.+}} : vector<1x8x16x1xf16>, i64, vector<1x8x16x1xindex>, vector<1x8x16x1xi1>

}

// -----
gpu.module @xevm_module {
gpu.func @store_8D_vector(%vec: vector<2x2x2x2x2x2x2x2xf32>,
    %source: memref<2x2x2x2x2x2x2x2xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset, %offset, %offset, %offset, %offset, %offset]
    {in_bounds = [true, true, true, true, true, true, true, true]}
    : vector<2x2x2x2x2x2x2x2xf32>, memref<2x2x2x2x2x2x2x2xf32>
  gpu.return
}

// The innermost extent of 2 f32 elements is not a multiple of any block width
// the 2D block store supports (16 f32 elements), so the write uses the
// scattered path on every target.
// CHECK-LABEL:  @store_8D_vector(
// CHECK-SAME:   %[[VEC:.+]]: vector<2x2x2x2x2x2x2x2xf32>,
// CHECK-SAME:   %[[SRC:.+]]: memref<2x2x2x2x2x2x2x2xf32>
// CHECK-NOT:    xegpu.store_nd
// CHECK:        %[[CST:.+]] = arith.constant dense<true> : vector<2x2x2x2x2x2x2x2xi1>
// CHECK-COUNT-8: vector.step
// CHECK-COUNT-7: vector.shape_cast
// CHECK-COUNT-8: vector.broadcast {{.*}} to vector<2x2x2x2x2x2x2x2xindex>
// CHECK-COUNT-7: arith.addi {{.*}} : vector<2x2x2x2x2x2x2x2xindex>
// CHECK:        %[[SPLAT:.+]] = vector.broadcast {{.*}} : index to vector<2x2x2x2x2x2x2x2xindex>
// CHECK:        %[[IDX:.+]] = arith.addi %[[SPLAT]], {{.*}} : vector<2x2x2x2x2x2x2x2xindex>
// CHECK:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SRC]] : memref<2x2x2x2x2x2x2x2xf32> -> index
// CHECK:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        xegpu.store %[[VEC]], %[[COLLAPSE_I]][%[[IDX]]], %[[CST]] : vector<2x2x2x2x2x2x2x2xf32>, i64, vector<2x2x2x2x2x2x2x2xindex>, vector<2x2x2x2x2x2x2x2xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @no_store_masked(%vec: vector<4xf32>,
    %source: memref<4xf32>, %offset: index) {
  %mask = arith.constant dense<[0, 1, 0, 1]> : vector<4xi1>
  vector.transfer_write %vec, %source[%offset], %mask
    {in_bounds = [true]}
    : vector<4xf32>, memref<4xf32>
  gpu.return
}

// CHECK-LABEL:  @no_store_masked(
// CHECK:        vector.transfer_write
}

// -----
gpu.module @xevm_module {
gpu.func @no_store_tensor(%vec: vector<8x16xf32>,
    %source: tensor<32x64xf32>, %offset: index) -> tensor<32x64xf32> {
  %0 = vector.transfer_write %vec, %source[%offset, %offset]
    {in_bounds = [true, true]}
    : vector<8x16xf32>, tensor<32x64xf32>
  gpu.return %0 : tensor<32x64xf32>
}

// CHECK-LABEL:  @no_store_tensor(
// CHECK:        vector.transfer_write
}

// -----
gpu.module @xevm_module {
gpu.func @no_store_non_unit_inner_stride(%vec: vector<8xf32>,
    %source: memref<32xf32, strided<[?], offset: ?>>, %offset: index) {
  vector.transfer_write %vec, %source[%offset]
    {in_bounds = [true]}
    : vector<8xf32>, memref<32xf32, strided<[?], offset: ?>>
  gpu.return
}

// CHECK-LABEL:  @no_store_non_unit_inner_stride(
// CHECK:        vector.transfer_write
}

// -----
gpu.module @xevm_module {
gpu.func @no_store_unsupported_map(%vec: vector<8x16xf32>,
    %source: memref<16x32x64xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset]
    {permutation_map = affine_map<(d0, d1, d2) -> (d0, d2)>,
    in_bounds = [true, true]}
    : vector<8x16xf32>, memref<16x32x64xf32>
  gpu.return
}

// CHECK-LABEL:  @no_store_unsupported_map(
// CHECK:        vector.transfer_write
}

// -----
gpu.module @xevm_module {
gpu.func @store_out_of_bounds_1D_vector(%vec: vector<8xf32>,
    %source: memref<8x16x32xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset, %offset]
    {in_bounds = [false]}
    : vector<8xf32>, memref<8x16x32xf32>
  gpu.return
}

// A 1D vector has no nd block instruction to get a boundary check from, so the
// out-of-bounds elements are masked off in the scattered path instead. Unlike a
// read, a store needs no padding counterpart - the masked lanes just are not
// written.
// CHECK-LABEL:  @store_out_of_bounds_1D_vector(
// CHECK-SAME:   %[[VEC:.+]]: vector<8xf32>,
// CHECK-SAME:   %[[SRC:.+]]: memref<8x16x32xf32>,
// CHECK-SAME:   %[[OFFSET:.+]]: index
// CHECK-DAG:    %[[DIM:.+]] = arith.constant dense<32> : vector<8xindex>
// CHECK:        %[[OFFSET_V:.+]] = vector.broadcast %[[OFFSET]] : index to vector<8xindex>
// CHECK:        %[[IDX:.+]] = arith.addi %{{.+}}, %[[OFFSET_V]] : vector<8xindex>
// CHECK:        %[[MASK:.+]] = arith.cmpi ult, %[[IDX]], %[[DIM]] : vector<8xindex>
// CHECK:        xegpu.store %[[VEC]], {{.*}}, %[[MASK]] : vector<8xf32>, i64, vector<8xindex>, vector<8xi1>
// CHECK-NOT:    arith.select
}

// -----
gpu.module @xevm_module {
gpu.func @store_to_subview(%vec: vector<8xf16>,
    %source: memref<4096x4096xf16>, %off1: index, %off2: index) {
  %subview = memref.subview %source[%off1, %off2] [256, 256] [1, 1]
      : memref<4096x4096xf16>
        to memref<256x256xf16, strided<[4096, 1], offset: ?>>
  vector.transfer_write %vec, %subview[%off2, %off2]
      {in_bounds = [true]}
      : vector<8xf16>, memref<256x256xf16, strided<[4096, 1], offset: ?>>
  gpu.return
}

// CHECK-LABEL:  @store_to_subview(
// CHECK-SAME:   %[[VEC:.+]]: vector<8xf16>,
// CHECK-SAME:   %[[SRC:.+]]: memref<4096x4096xf16>,
// CHECK-SAME:   %[[OFF1:.+]]: index, %[[OFF2:.+]]: index
// CHECK:        %[[CST:.+]] = arith.constant dense<true> : vector<8xi1>
// CHECK:        %[[SUBVIEW:.+]] = memref.subview %[[SRC]][%[[OFF1]], %[[OFF2]]] [256, 256] [1, 1]
// CHECK-SAME:     : memref<4096x4096xf16> to memref<256x256xf16, strided<[4096, 1], offset: ?>>
// CHECK:        %[[BB:.+]], %[[OFFSET:.+]], {{.*}}, {{.*}} = memref.extract_strided_metadata %[[SUBVIEW]]
// CHECK-SAME:     : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> memref<f16>, index, index, index, index, index
// CHECK:        %[[STEP:.+]] = vector.step : vector<8xindex>
// CHECK:        arith.muli {{.*}} : index
// CHECK:        arith.addi %[[OFFSET]]{{.*}} : index
// CHECK:        arith.addi {{.*}} : index
// CHECK:        %[[SPLAT:.+]] = vector.broadcast {{.*}} : index to vector<8xindex>
// CHECK:        %[[IDX:.+]] = arith.addi %[[SPLAT]], %[[STEP]] : vector<8xindex>
// CHECK:        %[[COLLAPSE:.+]] = memref.extract_aligned_pointer_as_index %[[SUBVIEW]]
// CHECK-SAME:     : memref<256x256xf16, strided<[4096, 1], offset: ?>> -> index
// CHECK:        %[[COLLAPSE_I:.+]] = arith.index_cast %[[COLLAPSE]] : index to i64
// CHECK:        xegpu.store %[[VEC]], %[[COLLAPSE_I]]{{\[}}%[[IDX]]{{\]}}, %[[CST]] : vector<8xf16>, i64, vector<8xindex>, vector<8xi1>
}

// -----
gpu.module @xevm_module {
gpu.func @store_2D_vector_addrspace3(%vec: vector<8x16xf32>,
    %source: memref<16x32xf32, 3>, %offset: index) {
  vector.transfer_write %vec, %source[%offset, %offset]
    {in_bounds = [true, true]}
    : vector<8x16xf32>, memref<16x32xf32, 3>
  gpu.return
}

// CHECK-LABEL: @store_2D_vector_addrspace3
// CHECK-SAME: %[[VEC:.+]]: vector<8x16xf32>
// CHECK-SAME: %[[SOURCE:.+]]: memref<16x32xf32, 3>
// CHECK-SAME: %[[OFFSET:.+]]: index
// CHECK: %[[MEM_DESC:.+]] = xegpu.create_mem_desc %[[SOURCE]] : memref<16x32xf32, 3> -> !xegpu.mem_desc<16x32xf32>
// CHECK: xegpu.store_matrix %[[VEC]], %[[MEM_DESC]][%[[OFFSET]], %[[OFFSET]]] : vector<8x16xf32>, !xegpu.mem_desc<16x32xf32>, index, index
// CHECK: gpu.return
}

// -----
gpu.module @xevm_module {
gpu.func @store_1D_vector_addrspace3(%vec: vector<8xf32>,
    %source: memref<32xf32, 3>, %offset: index) {
  vector.transfer_write %vec, %source[%offset]
    {in_bounds = [true]}
    : vector<8xf32>, memref<32xf32, 3>
  gpu.return
}

// CHECK-LABEL: @store_1D_vector_addrspace3
// CHECK-SAME: %[[VEC:.+]]: vector<8xf32>
// CHECK-SAME: %[[SOURCE:.+]]: memref<32xf32, 3>
// CHECK-SAME: %[[OFFSET:.+]]: index
// CHECK: %[[MEM_DESC:.+]] = xegpu.create_mem_desc %[[SOURCE]] : memref<32xf32, 3> -> !xegpu.mem_desc<32xf32>
// CHECK: xegpu.store_matrix %[[VEC]], %[[MEM_DESC]][%[[OFFSET]]] : vector<8xf32>, !xegpu.mem_desc<32xf32>, index
// CHECK: gpu.return
}

// -----
gpu.module @xevm_module {
gpu.func @no_store_addrspace3_out_of_bounds(%vec: vector<8xf32>,
    %source: memref<32xf32, 3>, %offset: index) {
  vector.transfer_write %vec, %source[%offset] {in_bounds = [false]}
    : vector<8xf32>, memref<32xf32, 3>
  gpu.return
}

// CHECK-LABEL: @no_store_addrspace3_out_of_bounds
// CHECK-NOT: xegpu.create_mem_desc
// CHECK-NOT: xegpu.store_matrix
// CHECK: vector.transfer_write
}

// -----
// The 1D vector is written along d0, so its elements are 64 apart in memory,
// but store_matrix writes its payload along the innermost dimension of the
// mem_desc. The store is left alone rather than writing the wrong elements.
gpu.module @xevm_module {
gpu.func @no_store_addrspace3_non_innermost_dim(%vec: vector<8xf32>,
    %source: memref<32x64xf32, 3>, %i: index, %j: index) {
  vector.transfer_write %vec, %source[%i, %j]
    {permutation_map = affine_map<(d0, d1) -> (d0)>, in_bounds = [true]}
    : vector<8xf32>, memref<32x64xf32, 3>
  gpu.return
}

// CHECK-LABEL: @no_store_addrspace3_non_innermost_dim
// CHECK-NOT: xegpu.create_mem_desc
// CHECK-NOT: xegpu.store_matrix
// CHECK: vector.transfer_write
}

// -----
gpu.module @xevm_module {
gpu.func @store_0D_vector_unsupported(%vec: vector<f32>,
    %source: memref<3xf32>, %offset: index) {
  vector.transfer_write %vec, %source[%offset]
    : vector<f32>, memref<3xf32>
  gpu.return
}

// CHECK-LABEL: @store_0D_vector_unsupported
// CHECK: vector.transfer_write
}

// -----
// A mask that only disables out-of-bounds lanes asks for what the boundary check
// of an nd block store does on its own, so it is dropped. Without block-store
// support the write has no other lowering that takes a mask yet.
gpu.module @xevm_module {
gpu.func @store_masked_out_of_bounds(%vec: vector<8x16xf32>,
    %source: memref<64x?xf32>, %i: index, %j: index) {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %dim = memref.dim %source, %c1 : memref<64x?xf32>
  %rem = arith.subi %dim, %j : index
  %mask = vector.create_mask %c8, %rem : vector<8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %source[%i, %j] {in_bounds = [true, true]}
      : vector<8x16xf32>, memref<64x?xf32>
  } : vector<8x16xi1>
  gpu.return
}

// STORE-ND-LABEL:  @store_masked_out_of_bounds(
// STORE-ND-SAME:   %[[VEC:.+]]: vector<8x16xf32>,
// STORE-ND-SAME:   %[[SRC:.+]]: memref<64x?xf32>, %[[I:.+]]: index, %[[J:.+]]: index
// STORE-ND-NOT:    vector.mask
// STORE-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[SRC]]
// STORE-ND-SAME:     -> !xegpu.tensor_desc<8x16xf32>{{$}}
// STORE-ND:        xegpu.store_nd %[[VEC]], %[[DESC]][%[[I]], %[[J]]]
// STORE-ND-NOT:    vector.mask

// STORE-SCATTER-LABEL:  @store_masked_out_of_bounds(
// STORE-SCATTER:        vector.mask
// STORE-SCATTER:          vector.transfer_write
}

// -----
// The tile of a tiled loop, written at index 0 of a subview sized by the tile,
// with a mask of the same sizes.
gpu.module @xevm_module {
gpu.func @store_masked_tile(%vec: vector<8x16xf32>,
    %source: memref<?x?xf32>, %i: index, %j: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = memref.dim %source, %c0 : memref<?x?xf32>
  %d1 = memref.dim %source, %c1 : memref<?x?xf32>
  %sz0 = affine.min affine_map<(d0)[s0] -> (8, s0 - d0)>(%i)[%d0]
  %sz1 = affine.min affine_map<(d0)[s0] -> (16, s0 - d0)>(%j)[%d1]
  %tile = memref.subview %source[%i, %j] [%sz0, %sz1] [1, 1]
    : memref<?x?xf32> to memref<?x?xf32, strided<[?, 1], offset: ?>>
  %mask = vector.create_mask %sz0, %sz1 : vector<8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %tile[%c0, %c0] {in_bounds = [true, true]}
      : vector<8x16xf32>, memref<?x?xf32, strided<[?, 1], offset: ?>>
  } : vector<8x16xi1>
  gpu.return
}

// STORE-ND-LABEL:  @store_masked_tile(
// STORE-ND-SAME:   %[[VEC:.+]]: vector<8x16xf32>,
// STORE-ND:        %[[TILE:.+]] = memref.subview
// STORE-ND-NOT:    vector.mask
// STORE-ND:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[TILE]]
// STORE-ND-SAME:     -> !xegpu.tensor_desc<8x16xf32>{{$}}
// STORE-ND:        xegpu.store_nd %[[VEC]], %[[DESC]][0, 0]
// STORE-ND-NOT:    vector.mask

// STORE-SCATTER-LABEL:  @store_masked_tile(
// STORE-SCATTER:        vector.mask
// STORE-SCATTER:          vector.transfer_write
}

// -----
// The mask keeps fewer rows than are in bounds, so the store is taken over a
// view of those rows, whose boundary check stops where the mask does.
gpu.module @xevm_module {
gpu.func @store_masked_in_bounds_rows(%vec: vector<8x16xf32>,
    %source: memref<64x64xf32>, %i: index, %j: index) {
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %mask = vector.create_mask %c4, %c16 : vector<8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %source[%i, %j] {in_bounds = [true, true]}
      : vector<8x16xf32>, memref<64x64xf32>
  } : vector<8x16xi1>
  gpu.return
}

// CHECK-LABEL:   @store_masked_in_bounds_rows(
// CHECK-SAME:    %[[VEC:.+]]: vector<8x16xf32>, %[[SRC:.+]]: memref<64x64xf32>, %[[I:.+]]: index, %[[J:.+]]: index
// STORE-ND-NOT:  vector.mask
// STORE-ND:      %[[VIEW:.+]] = memref.subview %[[SRC]][%{{.+}}, 0] [%{{.+}}, 64] [1, 1]
// STORE-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// STORE-ND:      xegpu.store_nd %[[VEC]], %[[DESC]][0, %[[J]]]
// STORE-SCATTER: vector.mask
}

// -----
// A mask of a group's rows on a store, as for a read.
gpu.module @xevm_module {
gpu.func @store_masked_group_rows(%vec: vector<32x64xf16>,
    %dst: memref<?x256xf16>, %start: index, %n: index, %rows: index) {
  %c64 = arith.constant 64 : index
  %mask = vector.create_mask %rows, %c64 : vector<32x64xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dst[%start, %n] {in_bounds = [true, true]}
      : vector<32x64xf16>, memref<?x256xf16>
  } : vector<32x64xi1>
  gpu.return
}

// CHECK-LABEL:   @store_masked_group_rows(
// CHECK-SAME:    %[[VEC:.+]]: vector<32x64xf16>, %[[DST:.+]]: memref<?x256xf16>, %[[START:.+]]: index, %[[N:.+]]: index, %[[ROWS:.+]]: index
// STORE-ND-NOT:  vector.mask
// STORE-ND:      %[[VIEW:.+]] = memref.subview %[[DST]][%{{.+}}, 0] [%{{.+}}, 256] [1, 1]
// STORE-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[VIEW]]
// STORE-ND:      xegpu.store_nd %[[VEC]], %[[DESC]][0, %[[N]]]
// STORE-SCATTER: vector.mask
}

// -----
// A tile tail mask on a store, as for a read, with arith.minsi.
gpu.module @xevm_module {
gpu.func @store_masked_tile_tail(%vec: vector<32x64xf16>,
    %dst: memref<?x256xf16>, %i: index, %j: index) {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %rows = memref.dim %dst, %c0 : memref<?x256xf16>
  %left = arith.subi %rows, %i : index
  %m = arith.minsi %left, %c32 : index
  %mask = vector.create_mask %m, %c64 : vector<32x64xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dst[%i, %j] {in_bounds = [true, true]}
      : vector<32x64xf16>, memref<?x256xf16>
  } : vector<32x64xi1>
  gpu.return
}

// CHECK-LABEL:   @store_masked_tile_tail(
// CHECK-SAME:    %[[VEC:.+]]: vector<32x64xf16>, %[[DST:.+]]: memref<?x256xf16>, %[[I:.+]]: index, %[[J:.+]]: index
// STORE-ND-NOT:  vector.mask
// STORE-ND-NOT:  memref.subview
// STORE-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[DST]]
// STORE-ND:      xegpu.store_nd %[[VEC]], %[[DESC]][%[[I]], %[[J]]]
// STORE-SCATTER: vector.mask
}

// -----
// An nd block store cannot transpose, and the scattered store does not take a
// mask yet.
gpu.module @xevm_module {
gpu.func @no_store_masked_transposed(%vec: vector<8x16xf32>,
    %source: memref<?x64xf32>, %i: index, %j: index) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %dim = memref.dim %source, %c0 : memref<?x64xf32>
  %rem = arith.subi %dim, %i : index
  %mask = vector.create_mask %rem, %c8 : vector<16x8xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %source[%i, %j]
      {permutation_map = affine_map<(d0, d1) -> (d1, d0)>,
       in_bounds = [true, true]} : vector<8x16xf32>, memref<?x64xf32>
  } : vector<16x8xi1>
  gpu.return
}

// CHECK-LABEL:  @no_store_masked_transposed(
// CHECK-NOT:    xegpu.store
// CHECK:        vector.mask
// CHECK:          vector.transfer_write
}

// -----
// A masked write to SLM has no lowering that takes the mask yet.
gpu.module @xevm_module {
gpu.func @no_store_masked_addrspace3(%vec: vector<8x16xf32>,
    %source: memref<64x64xf32, 3>, %i: index, %j: index) {
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %mask = vector.create_mask %c8, %c16 : vector<8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %source[%i, %j] {in_bounds = [true, true]}
      : vector<8x16xf32>, memref<64x64xf32, 3>
  } : vector<8x16xi1>
  gpu.return
}

// CHECK-LABEL:  @no_store_masked_addrspace3(
// CHECK-NOT:    xegpu.store_matrix
// CHECK:        vector.mask
// CHECK:          vector.transfer_write
}

// -----
// A one-plane write is taken over a slice of its plane, whose boundary check
// stops at the plane's last row, so a mask past it is dropped.
gpu.module @xevm_module {
gpu.func @store_masked_high_dim_row_tail_from_plane(%vec: vector<1x8x16xf32>,
    %dst: memref<2x12x16xf32>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %mask = vector.constant_mask [1, 4, 16] : vector<1x8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dst[%c0, %c8, %c0]
      {in_bounds = [true, true, true]}
      : vector<1x8x16xf32>, memref<2x12x16xf32>
  } : vector<1x8x16xi1>
  gpu.return
}

// CHECK-LABEL:   @store_masked_high_dim_row_tail_from_plane(
// CHECK-SAME:    %[[VEC:.+]]: vector<1x8x16xf32>, %[[DST:.+]]: memref<2x12x16xf32>
// STORE-ND-NOT:  vector.mask
// STORE-ND:      %[[PLANE:.+]] = memref.subview %[[DST]][0, 0, 0] [1, 12, 16] [1, 1, 1]
// STORE-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// STORE-ND:      xegpu.store_nd %[[VEC]], %[[DESC]][0, 8, 0]
// STORE-SCATTER: vector.mask
}

// -----
// A write of two planes takes the stacked surface, whose boundary check would
// not stop it at the bottom of plane 0: the mask is kept.
gpu.module @xevm_module {
gpu.func @no_store_masked_high_dim_row_tail(%vec: vector<2x8x16xf32>,
    %dst: memref<3x12x16xf32>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %mask = vector.constant_mask [2, 4, 16] : vector<2x8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dst[%c0, %c8, %c0]
      {in_bounds = [true, true, true]}
      : vector<2x8x16xf32>, memref<3x12x16xf32>
  } : vector<2x8x16xi1>
  gpu.return
}

// CHECK-LABEL:  @no_store_masked_high_dim_row_tail(
// CHECK-NOT:    xegpu.store_nd
// CHECK:        vector.mask
// CHECK:          vector.transfer_write
}

// -----
// A mask along the innermost dim of a high-D store is still dropped: the
// boundary check stops at the end of each row.
gpu.module @xevm_module {
gpu.func @store_masked_high_dim_column_tail(%vec: vector<1x8x16xf32>,
    %dst: memref<2x12x24xf32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %mask = vector.constant_mask [1, 8, 8] : vector<1x8x16xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dst[%c0, %c0, %c16]
      {in_bounds = [true, true, true]}
      : vector<1x8x16xf32>, memref<2x12x24xf32>
  } : vector<1x8x16xi1>
  gpu.return
}

// CHECK-LABEL:     @store_masked_high_dim_column_tail(
// STORE-ND-NOT:    vector.mask
// STORE-ND:        xegpu.store_nd {{.*}} : vector<1x8x16xf32>, !xegpu.tensor_desc<1x8x16xf32
// STORE-SCATTER:   vector.mask
}

// -----
// A one-plane write past its plane's rows is taken over a slice of that plane.
gpu.module @xevm_module {
gpu.func @store_nd_high_dim_row_tail_from_plane(%vec: vector<1x16x32xf16>,
    %dst: memref<2x24x32xf16>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  vector.transfer_write %vec, %dst[%c0, %c16, %c0]
    {in_bounds = [true, false, true]}
    : vector<1x16x32xf16>, memref<2x24x32xf16>
  gpu.return
}

// CHECK-LABEL:   @store_nd_high_dim_row_tail_from_plane(
// CHECK-SAME:    %[[VEC:.+]]: vector<1x16x32xf16>, %[[DST:.+]]: memref<2x24x32xf16>
// STORE-ND:      %[[PLANE:.+]] = memref.subview %[[DST]][0, 0, 0] [1, 24, 32] [1, 1, 1]
// STORE-ND:      %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// STORE-ND:      xegpu.store_nd %[[VEC]], %[[DESC]][0, 16, 0]
// STORE-SCATTER: xegpu.store {{.*}} : vector<1x16x32xf16>
}

// -----
// A write of two planes takes the stacked surface, whose block boundary check
// would not stop it at the bottom of plane 0: it takes the scattered path,
// which masks the rows past it.
gpu.module @xevm_module {
gpu.func @no_store_nd_high_dim_row_tail(%vec: vector<2x16x32xf16>,
    %dst: memref<3x24x32xf16>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  vector.transfer_write %vec, %dst[%c0, %c16, %c0]
    {in_bounds = [true, false, true]}
    : vector<2x16x32xf16>, memref<3x24x32xf16>
  gpu.return
}

// CHECK-LABEL:  @no_store_nd_high_dim_row_tail(
// CHECK-NOT:    xegpu.store_nd
// CHECK:        xegpu.store {{.*}} : vector<2x16x32xf16>, i64, vector<2x16x32xindex>, vector<2x16x32xi1>
}

// -----
// A high-D write past a plane's columns still takes store_nd.
gpu.module @xevm_module {
gpu.func @store_nd_high_dim_column_tail(%vec: vector<1x16x32xf16>,
    %dst: memref<2x24x32xf16>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  vector.transfer_write %vec, %dst[%c0, %c0, %c16]
    {in_bounds = [true, true, false]}
    : vector<1x16x32xf16>, memref<2x24x32xf16>
  gpu.return
}

// CHECK-LABEL:     @store_nd_high_dim_column_tail(
// STORE-ND:        xegpu.store_nd {{.*}}[0, 0, 16] : vector<1x16x32xf16>, !xegpu.tensor_desc<1x16x32xf16>
// STORE-SCATTER:   xegpu.store {{.*}} : vector<1x16x32xf16>
}
