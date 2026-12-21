
// RUN: mlir-opt  --xevm-attach-target='module=xevm_* chip=cri' \
// RUN: --test-xegpu-sg-to-lane-distribute --split-input-file %s | FileCheck %s


gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @create_nd_tdesc
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[TD:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<256x256xf16> -> !xegpu.tensor_desc<16x16xf16>
gpu.func @create_nd_tdesc(%arg0: memref<256x256xf16>) {
  %c0 = arith.constant 0 : index
  %0 = xegpu.create_nd_tdesc %arg0 : memref<256x256xf16>
    -> !xegpu.tensor_desc<16x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @cerate_nd_tedesc_nonmemref_source
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[TD:.*]] = xegpu.create_nd_tdesc %{{.*}}, shape : [256, 256], strides : [256, 1] : ui64 -> !xegpu.tensor_desc<16x16xf16>
gpu.func @cerate_nd_tedesc_nonmemref_source(%arg0: ui64) {
  %c0 = arith.constant 0 : index
  %0 = xegpu.create_nd_tdesc %arg0, shape : [256, 256], strides : [256, 1] : ui64
    -> !xegpu.tensor_desc<16x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @load_nd
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] : !xegpu.tensor_desc<16x16xf16> -> vector<16xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<16xf16> to vector<16x1xf16>
gpu.func @load_nd() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf16>
  %1 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @load_nd_packed
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] <{packed}> : !xegpu.tensor_desc<16x16xf16> -> vector<16xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<16xf16> to vector<16x1xf16>
gpu.func @load_nd_packed() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf16>
  %1 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>}>
    : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @load_nd_transpose
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] <{transpose = array<i64: 1, 0>}> : !xegpu.tensor_desc<16x8xf32> -> vector<8xf32>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<8xf32> to vector<1x8xf32>
gpu.func @load_nd_transpose() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<16x8xf32>
  %1 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<16x8xf32> -> vector<16x8xf32>
  gpu.return
}

// >2D load with unit leading dims: packed set from the inner lane_data.
// CHECK-LABEL: gpu.func @load_nd_packed_4d
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]], %[[C0]], %[[C0]]] <{packed}> : !xegpu.tensor_desc<1x1x16x16xf16> -> vector<16xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<16xf16> to vector<1x1x16x1xf16>
gpu.func @load_nd_packed_4d() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<1x1x16x16xf16>
  %1 = xegpu.load_nd %0[%c0, %c0, %c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 2, 1]>}>
    : !xegpu.tensor_desc<1x1x16x16xf16> -> vector<1x1x16x16xf16>
  gpu.return
}

// >2D load with unit leading dims: transposed on the inner 2D tile.
// CHECK-LABEL: gpu.func @load_nd_transpose_4d
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]], %[[C0]], %[[C0]]] <{transpose = array<i64: 1, 0>}> : !xegpu.tensor_desc<1x1x16x8xf32> -> vector<8xf32>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<8xf32> to vector<1x1x1x8xf32>
gpu.func @load_nd_transpose_4d() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<1x1x16x8xf32>
  %1 = xegpu.load_nd %0[%c0, %c0, %c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 1, 16, 1], lane_data = [1, 1, 1, 1]>}>
    : !xegpu.tensor_desc<1x1x16x8xf32> -> vector<1x1x16x8xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @load_nd_array_length
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] : !xegpu.tensor_desc<32x16xf16, #xegpu.block_tdesc_attr<array_length = 2 : i64>> -> vector<64xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<64xf16> to vector<64x1xf16>
gpu.func @load_nd_array_length() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<32x16xf16, #xegpu.block_tdesc_attr<array_length = 2>>
  %1 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<32x16xf16, #xegpu.block_tdesc_attr<array_length = 2>> -> vector<64x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @store_nd
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] : !xegpu.tensor_desc<16x16xf16> -> vector<16xf16>
// CHECK: %[[CAST2:.*]] = vector.shape_cast %[[LOAD]] : vector<16xf16> to vector<16x1xf16>
// CHECK: %[[CAST3:.*]] = vector.shape_cast %[[CAST2]] : vector<16x1xf16> to vector<16xf16>
// CHECK: xegpu.store_nd %[[CAST3]], %{{.*}}[%[[C0]], %[[C0]]] : vector<16xf16>, !xegpu.tensor_desc<16x16xf16>
gpu.func @store_nd() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf16>
  %1 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf16>
  %2 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
  xegpu.store_nd %2, %1[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : vector<16x16xf16>, !xegpu.tensor_desc<16x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @dpas
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<8x1xf32>
// CHECK-DAG: %[[LOAD0:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] : !xegpu.tensor_desc<8x16xf16> -> vector<8xf16>
// CHECK-DAG: %[[CAST2:.*]] = vector.shape_cast %[[LOAD0]] : vector<8xf16> to vector<8x1xf16>
// CHECK-DAG: %[[LOAD1:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] <{packed}> : !xegpu.tensor_desc<16x16xf16> -> vector<16xf16>
// CHECK-DAG: %[[CAST3:.*]] = vector.shape_cast %[[LOAD1]] : vector<16xf16> to vector<16x1xf16>
// CHECK-DAG: %[[CAST4:.*]] = vector.shape_cast %[[CST]] : vector<8x1xf32> to vector<8xf32>
// CHECK-DAG: %[[CAST5:.*]] = vector.shape_cast %[[CAST3]] : vector<16x1xf16> to vector<16xf16>
// CHECK-DAG: %[[CAST6:.*]] = vector.shape_cast %[[CAST2]] : vector<8x1xf16> to vector<8xf16>
// CHECK: %[[DPAS:.*]] = xegpu.dpas %[[CAST6]], %[[CAST5]], %[[CAST4]] : vector<8xf16>, vector<16xf16>, vector<8xf32> -> vector<8xf32>
// CHECK: %[[CAST7:.*]] = vector.shape_cast %[[DPAS]] : vector<8xf32> to vector<8x1xf32>
// CHECK: gpu.return
gpu.func @dpas() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<8x16xf16>
  %1 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf16>
  %5 = arith.constant dense<0.0> : vector<8x16xf32>
  %2 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
  %3 = xegpu.load_nd %1[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>}>
    : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
  %4 = xegpu.dpas %2, %3, %5 <{layout_a = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, layout_b = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, layout_cd = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32>  -> vector<8x16xf32>
  %anchor = xegpu.convert_layout %4
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @elementwise
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[CST:.*]] = arith.constant dense<1.000000e+00> : vector<16x1xf32>
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[%[[C0]], %[[C0]]] : !xegpu.tensor_desc<16x16xf32> -> vector<16xf32>
// CHECK: %[[CAST2:.*]] = vector.shape_cast %[[LOAD]] : vector<16xf32> to vector<16x1xf32>
// CHECK: %[[ADD:.*]] = arith.addf %[[CAST2]], %[[CST]] : vector<16x1xf32>
// CHECK: gpu.return
gpu.func @elementwise() {
  %c0 = arith.constant 0 : index
  %0 = arith.constant dense<1.0> : vector<16x16xf32>
  %1 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf32>
  %2 = xegpu.load_nd %1[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<16x16xf32> -> vector<16x16xf32>
  %3 = arith.addf %0, %2
    : vector<16x16xf32>
  %cl3 = xegpu.convert_layout %3
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<16x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @arith_constant
// CHECK: %[[CST:.*]] = arith.constant dense<1.000000e+00> : vector<16x1xf32>
// CHECK: gpu.return
gpu.func @arith_constant() {
  %0 = arith.constant dense<1.0> : vector<16x16xf32>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<16x16xf32>
  gpu.return
}

// Non-splat constant: each lane extracts the element it owns from the full
// constant and inserts its lane_data-sized block into the distributed vector.
// CHECK-LABEL: gpu.func @arith_constant_non_splat
// CHECK: %[[CST:.*]] = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xindex>
// CHECK: %[[LANE:.*]] = gpu.lane_id
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<1xindex>
// CHECK: %[[ELEM:.*]] = vector.extract %[[CST]][%{{.*}}] : index from vector<16xindex>
// CHECK: %[[BLK:.*]] = vector.from_elements %[[ELEM]] : vector<1xindex>
// CHECK: %[[RES:.*]] = vector.insert_strided_slice %[[BLK]], %[[ZERO]] offsets = [0], strides = [1] : vector<1xindex> into vector<1xindex>
// CHECK: gpu.return
gpu.func @arith_constant_non_splat() {
  %0 = arith.constant
    {layout_result_0 = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>}
    dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xindex>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>
    }> : vector<16xindex>
  gpu.return
}

// With lane_data > 1 each lane owns a lane_data-sized block, so multiple
// elements are extracted, reassembled into the block, and placed with
// insert_strided_slice.
// CHECK-LABEL: gpu.func @arith_constant_non_splat_lane_data
// CHECK: %[[CST:.*]] = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]> : vector<32xindex>
// CHECK: %[[LANE:.*]] = gpu.lane_id
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<2xindex>
// CHECK: %[[ELEM0:.*]] = vector.extract %[[CST]][%{{.*}}] : index from vector<32xindex>
// CHECK: %[[ELEM1:.*]] = vector.extract %[[CST]][%{{.*}}] : index from vector<32xindex>
// CHECK: %[[BLK:.*]] = vector.from_elements %[[ELEM0]], %[[ELEM1]] : vector<2xindex>
// CHECK: %[[RES:.*]] = vector.insert_strided_slice %[[BLK]], %[[ZERO]] offsets = [0], strides = [1] : vector<2xindex> into vector<2xindex>
// CHECK: gpu.return
gpu.func @arith_constant_non_splat_lane_data() {
  %0 = arith.constant
    {layout_result_0 = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 2]>, dims = [0]>}
    dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]> : vector<32xindex>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 2]>, dims = [0]>
    }> : vector<32xindex>
  gpu.return
}

// 2D non-splat constant with vertical lane_data [2, 1]. The distributed type
// is vector<4x2xindex>. Each [2, 1] block is correctly placed vertically in
// the result (same column, adjacent rows).
// CHECK-LABEL: gpu.func @arith_constant_non_splat_2d_vertical_lanedata
// CHECK: %[[CST:.*]] = arith.constant dense<{{.*}}> : vector<4x32xindex>
// CHECK: %[[LANE:.*]] = gpu.lane_id
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<4x2xindex>
// CHECK: %[[E0:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[E1:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[B0:.*]] = vector.from_elements %[[E0]], %[[E1]] : vector<2x1xindex>
// CHECK: %[[I0:.*]] = vector.insert_strided_slice %[[B0]], %[[ZERO]] offsets = [0, 0], strides = [1, 1] : vector<2x1xindex> into vector<4x2xindex>
// CHECK: %[[E2:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[E3:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[B1:.*]] = vector.from_elements %[[E2]], %[[E3]] : vector<2x1xindex>
// CHECK: %[[I1:.*]] = vector.insert_strided_slice %[[B1]], %[[I0]] offsets = [0, 1], strides = [1, 1] : vector<2x1xindex> into vector<4x2xindex>
// CHECK: %[[E4:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[E5:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[B2:.*]] = vector.from_elements %[[E4]], %[[E5]] : vector<2x1xindex>
// CHECK: %[[I2:.*]] = vector.insert_strided_slice %[[B2]], %[[I1]] offsets = [2, 0], strides = [1, 1] : vector<2x1xindex> into vector<4x2xindex>
// CHECK: %[[E6:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[E7:.*]] = vector.extract %[[CST]][%{{.*}}, %{{.*}}] : index from vector<4x32xindex>
// CHECK: %[[B3:.*]] = vector.from_elements %[[E6]], %[[E7]] : vector<2x1xindex>
// CHECK: %[[I3:.*]] = vector.insert_strided_slice %[[B3]], %[[I2]] offsets = [2, 1], strides = [1, 1] : vector<2x1xindex> into vector<4x2xindex>
// CHECK: gpu.return
gpu.func @arith_constant_non_splat_2d_vertical_lanedata() {
  %0 = arith.constant
    {layout_result_0 = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>}
    dense<[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
           [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63],
           [64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95],
           [96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127]]> : vector<4x32xindex>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>
    }> : vector<4x32xindex>
  gpu.return
}

// CHECK-LABEL: gpu.func @prefetch_nd
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: xegpu.prefetch_nd %{{.*}}[%[[C0]], %[[C0]]] : !xegpu.tensor_desc<16x16xf16>
// CHECK: gpu.return
gpu.func @prefetch_nd() {
  %c0 = arith.constant 0 : index
  %0 = "test.some_op"() : () -> !xegpu.tensor_desc<16x16xf16>
  xegpu.prefetch_nd %0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
    : !xegpu.tensor_desc<16x16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @scatter_load
// CHECK: %[[OFFSET:.*]] = arith.constant dense<12> : vector<1xindex>
// CHECK: %[[MASK:.*]] = arith.constant dense<true> : vector<1xi1>
// CHECK: %[[LOAD:.*]] = xegpu.load %arg0[%[[OFFSET]]], %[[MASK]]
// CHECK-SAME: : memref<256xf16>, vector<1xindex>, vector<1xi1> -> vector<1xf16>
gpu.func @scatter_load(%src: memref<256xf16>) {
  %offset = arith.constant dense<12> : vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %0 = xegpu.load %src[%offset], %mask
    <{layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}>
    : memref<256xf16>, vector<16xindex>, vector<16xi1> -> vector<16xf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @scatter_store
// CHECK: %[[OFFSET:.*]] = arith.constant dense<12> : vector<1xindex>
// CHECK: %[[MASK:.*]] = arith.constant dense<true> : vector<1xi1>
// CHECK: %[[LOAD:.*]] = xegpu.load %arg0[%[[OFFSET]]], %[[MASK]]
// CHECK-SAME: : memref<256xf16>, vector<1xindex>, vector<1xi1> -> vector<1xf16>
// CHECK: xegpu.store %[[LOAD]], %arg0[%[[OFFSET]]], %[[MASK]]
// CHECK-SAME: : vector<1xf16>, memref<256xf16>, vector<1xindex>, vector<1xi1>
gpu.func @scatter_store(%src: memref<256xf16>) {
  %offset = arith.constant dense<12> : vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %0 = xegpu.load %src[%offset], %mask
    <{layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}>
    : memref<256xf16>, vector<16xindex>, vector<16xi1> -> vector<16xf16>
  xegpu.store %0, %src[%offset], %mask
    <{layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}>
    : vector<16xf16>, memref<256xf16>, vector<16xindex>, vector<16xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @scatter_ops_with_leading_dims
// CHECK: %[[MASK:.*]] = arith.constant dense<true> : vector<1x1x1xi1>
// CHECK: %[[OFFSET:.*]] = arith.constant dense<12> : vector<1x1x1xindex>
// CHECK: %[[V1:.*]] = vector.shape_cast %[[OFFSET]] : vector<1x1x1xindex> to vector<1xindex>
// CHECK: %[[V2:.*]] = vector.shape_cast %[[MASK]] : vector<1x1x1xi1> to vector<1xi1>
// CHECK: %[[LOAD:.*]] = xegpu.load %arg0[%[[V1]]], %[[V2]]
// CHECK-SAME: : memref<256xf16>, vector<1xindex>, vector<1xi1> -> vector<1xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] : vector<1xf16> to vector<1x1x1xf16>
// CHECK: %[[CAST2:.*]] = vector.shape_cast %[[CAST]] : vector<1x1x1xf16> to vector<1xf16>
// CHECK: %[[V3:.*]] = vector.shape_cast %[[OFFSET]] : vector<1x1x1xindex> to vector<1xindex>
// CHECK: %[[V4:.*]] = vector.shape_cast %[[MASK]] : vector<1x1x1xi1> to vector<1xi1>
// CHECK: xegpu.store %[[CAST2]], %arg0[%[[V3]]], %[[V4]]
// CHECK-SAME: : vector<1xf16>, memref<256xf16>, vector<1xindex>, vector<1xi1>
gpu.func @scatter_ops_with_leading_dims(%src: memref<256xf16>) {
  %mask = arith.constant dense<1> : vector<1x1x16xi1>
  %offset = arith.constant dense<12> : vector<1x1x16xindex>
  %0 = xegpu.load %src[%offset], %mask
    <{layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>}>
    : memref<256xf16>, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf16>
  xegpu.store %0, %src[%offset], %mask
    <{layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>}>
    : vector<1x1x16xf16>, memref<256xf16>, vector<1x1x16xindex>, vector<1x1x16xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_reduction
// CHECK:     %[[CST:.*]] = arith.constant 1.000000e+00 : f32
// CHECK:     %[[LANE_RED:.*]] = vector.reduction <add>, %[[CAST:.*]] : vector<2xf32> into f32
// CHECK-DAG: %[[C16_1:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i32
// CHECK:     %[[SHUFFLE1:.*]], %{{.*}} = gpu.shuffle xor %[[LANE_RED]], %[[C1]], %[[C16_1]] : f32
// CHECK:     %[[ADD1:.*]] = arith.addf %[[LANE_RED]], %[[SHUFFLE1]] : f32
// CHECK-DAG: %[[C16_2:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
// CHECK:     %[[SHUFFLE2:.*]], %{{.*}} = gpu.shuffle xor %[[ADD1]], %[[C2]], %[[C16_2]] : f32
// CHECK:     %[[ADD2:.*]] = arith.addf %[[ADD1]], %[[SHUFFLE2]] : f32
// CHECK-DAG: %[[C16_3:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
// CHECK:     %[[SHUFFLE3:.*]], %{{.*}} = gpu.shuffle xor %[[ADD2]], %[[C4]], %[[C16_3]] : f32
// CHECK:     %[[ADD3:.*]] = arith.addf %[[ADD2]], %[[SHUFFLE3]] : f32
// CHECK-DAG: %[[C16_4:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
// CHECK:     %[[SHUFFLE4:.*]], %{{.*}} = gpu.shuffle xor %[[ADD3]], %[[C8]], %[[C16_4]] : f32
// CHECK:     %[[ADD4:.*]] = arith.addf %[[ADD3]], %[[SHUFFLE4]] : f32
// CHECK:     %[[FINAL:.*]] = arith.addf %[[ADD4]], %[[CST]] : f32
gpu.func @vector_reduction() {
  %acc = arith.constant 1.0 : f32
  %0 = "test.some_op"() : () -> vector<32xf32>
  %2 = vector.reduction <add>, %0, %acc : vector<32xf32> into f32
  %anchor = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16], lane_data = [1]>, dims = [0]>
    }> : f32
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_dim1_distributed_dim1_reduction
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<2x1xf32>
// CHECK-DAG: %[[CST_0:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK-DAG: %[[CST_1:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK: %[[V0:.*]] = vector.extract_strided_slice %[[CST]] offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : vector<2x1xf32> to vector<1x1xf32>
// CHECK: %[[V1:.*]] = vector.shape_cast %[[V0]] : vector<1x1xf32> to vector<1xf32>
// CHECK: %[[V2:.*]] = vector.extract %[[CST_0]][0] : f32 from vector<2xf32>
// CHECK: %[[V3:.*]] = vector.reduction <add>, %[[V1]] : vector<1xf32> into f32
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i32
// CHECK: %[[SHUFFLE1:.*]], %{{.*}} = gpu.shuffle xor %[[V3]], %[[C1]], %[[C16]] : f32
// CHECK: %[[V4:.*]] = arith.addf %[[V3]], %[[SHUFFLE1]] : f32
// CHECK-DAG: %[[C16_2:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[SHUFFLE2:.*]], %{{.*}} = gpu.shuffle xor %[[V4]], %[[C2]], %[[C16_2]] : f32
// CHECK: %[[V5:.*]] = arith.addf %[[V4]], %[[SHUFFLE2]] : f32
// CHECK-DAG: %[[C16_3:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
// CHECK: %[[SHUFFLE3:.*]], %{{.*}} = gpu.shuffle xor %[[V5]], %[[C4]], %[[C16_3]] : f32
// CHECK: %[[V6:.*]] = arith.addf %[[V5]], %[[SHUFFLE3]] : f32
// CHECK-DAG: %[[C16_4:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
// CHECK: %[[SHUFFLE4:.*]], %{{.*}} = gpu.shuffle xor %[[V6]], %[[C8]], %[[C16_4]] : f32
// CHECK: %[[V7:.*]] = arith.addf %[[V6]], %[[SHUFFLE4]] : f32
// CHECK: %[[V8:.*]] = arith.addf %[[V7]], %[[V2]] : f32
// CHECK: %[[V9:.*]] = vector.insert %[[V8]], %[[CST_1]] [0] : f32 into vector<2xf32>
// CHECK: %[[V10:.*]] = vector.extract_strided_slice %[[CST]] offsets = [1, 0], sizes = [1, 1], strides = [1, 1] : vector<2x1xf32> to vector<1x1xf32>
// CHECK: %[[V11:.*]] = vector.shape_cast %[[V10]] : vector<1x1xf32> to vector<1xf32>
// CHECK: %[[V12:.*]] = vector.extract %[[CST_0]][1] : f32 from vector<2xf32>
// CHECK: %[[V13:.*]] = vector.reduction <add>, %[[V11]] : vector<1xf32> into f32
// CHECK-DAG: %[[C16_5:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C1_2:.*]] = arith.constant 1 : i32
// CHECK: %[[SHUFFLE5:.*]], %{{.*}} = gpu.shuffle xor %[[V13]], %[[C1_2]], %[[C16_5]] : f32
// CHECK: %[[V14:.*]] = arith.addf %[[V13]], %[[SHUFFLE5]] : f32
// CHECK-DAG: %[[C16_6:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C2_2:.*]] = arith.constant 2 : i32
// CHECK: %[[SHUFFLE6:.*]], %{{.*}} = gpu.shuffle xor %[[V14]], %[[C2_2]], %[[C16_6]] : f32
// CHECK: %[[V15:.*]] = arith.addf %[[V14]], %[[SHUFFLE6]] : f32
// CHECK-DAG: %[[C16_7:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C4_2:.*]] = arith.constant 4 : i32
// CHECK: %[[SHUFFLE7:.*]], %{{.*}} = gpu.shuffle xor %[[V15]], %[[C4_2]], %[[C16_7]] : f32
// CHECK: %[[V16:.*]] = arith.addf %[[V15]], %[[SHUFFLE7]] : f32
// CHECK-DAG: %[[C16_8:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C8_2:.*]] = arith.constant 8 : i32
// CHECK: %[[SHUFFLE8:.*]], %{{.*}} = gpu.shuffle xor %[[V16]], %[[C8_2]], %[[C16_8]] : f32
// CHECK: %[[V17:.*]] = arith.addf %[[V16]], %[[SHUFFLE8]] : f32
// CHECK: %[[V18:.*]] = arith.addf %[[V17]], %[[V12]] : f32
// CHECK: %[[V19:.*]] = vector.insert %[[V18]], %[[V9]] [1] : f32 into vector<2xf32>
gpu.func @vector_multi_reduction_dim1_distributed_dim1_reduction(%laneid: index) {
  %c0 = arith.constant 0 : index
  %src = arith.constant dense<0.0>  : vector<2x16xf32>
  %acc = arith.constant dense<0.0>  : vector<2xf32>
  %1 = vector.multi_reduction <add>, %src, %acc
      [1] : vector<2x16xf32> to vector<2xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [1]>
    }> : vector<2xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_dim0_distributed_dim0_reduction
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<1x2xf32>
// CHECK-DAG: %[[CST_0:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK-DAG: %[[CST_1:.*]] = arith.constant dense<0.000000e+00> : vector<2xf32>
// CHECK: %[[V0:.*]] = vector.extract_strided_slice %[[CST]] offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : vector<1x2xf32> to vector<1x1xf32>
// CHECK: %[[V1:.*]] = vector.shape_cast %[[V0]] : vector<1x1xf32> to vector<1xf32>
// CHECK: %[[V2:.*]] = vector.extract %[[CST_0]][0] : f32 from vector<2xf32>
// CHECK: %[[V3:.*]] = vector.reduction <add>, %[[V1]] : vector<1xf32> into f32
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i32
// CHECK: %[[SHUFFLE1:.*]], %{{.*}} = gpu.shuffle xor %[[V3]], %[[C1]], %[[C16]] : f32
// CHECK: %[[V4:.*]] = arith.addf %[[V3]], %[[SHUFFLE1:.*]] : f32
// CHECK-DAG: %[[C16_2:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[SHUFFLE2:.*]], %{{.*}} = gpu.shuffle xor %[[V4]], %[[C2]], %[[C16_2]] : f32
// CHECK: %[[V5:.*]] = arith.addf %[[V4]], %[[SHUFFLE2]] : f32
// CHECK-DAG: %[[C16_3:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
// CHECK: %[[SHUFFLE3:.*]], %{{.*}} = gpu.shuffle xor %[[V5]], %[[C4]], %[[C16_3]] : f32
// CHECK: %[[V6:.*]] = arith.addf %[[V5]], %[[SHUFFLE3]] : f32
// CHECK-DAG: %[[C16_4:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
// CHECK: %[[SHUFFLE4:.*]], %{{.*}} = gpu.shuffle xor %[[V6]], %[[C8]], %[[C16_4]] : f32
// CHECK: %[[V7:.*]] = arith.addf %[[V6]], %[[SHUFFLE4]] : f32
// CHECK: %[[V8:.*]] = arith.addf %[[V7]], %[[V2]] : f32
// CHECK: %[[V9:.*]] = vector.insert %[[V8]], %[[CST_1]] [0] : f32 into vector<2xf32>
// CHECK: %[[V10:.*]] = vector.extract_strided_slice %[[CST]] offsets = [0, 1], sizes = [1, 1], strides = [1, 1] : vector<1x2xf32> to vector<1x1xf32>
// CHECK: %[[V11:.*]] = vector.shape_cast %[[V10]] : vector<1x1xf32> to vector<1xf32>
// CHECK: %[[V12:.*]] = vector.extract %[[CST_0]][1] : f32 from vector<2xf32>
// CHECK: %[[V13:.*]] = vector.reduction <add>, %[[V11]] : vector<1xf32> into f32
// CHECK-DAG: %[[C16_5:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C1_2:.*]] = arith.constant 1 : i32
// CHECK: %[[SHUFFLE5:.*]], %{{.*}} = gpu.shuffle xor %[[V13]], %[[C1_2]], %[[C16_5]] : f32
// CHECK: %[[V14:.*]] = arith.addf %[[V13]], %[[SHUFFLE5]] : f32
// CHECK-DAG: %[[C16_6:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C2_2:.*]] = arith.constant 2 : i32
// CHECK: %[[SHUFFLE6:.*]], %{{.*}} = gpu.shuffle xor %[[V14]], %[[C2_2]], %[[C16_6]] : f32
// CHECK: %[[V15:.*]] = arith.addf %[[V14]], %[[SHUFFLE6]] : f32
// CHECK-DAG: %[[C16_7:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C4_2:.*]] = arith.constant 4 : i32
// CHECK: %[[SHUFFLE7:.*]], %{{.*}} = gpu.shuffle xor %[[V15]], %[[C4_2]], %[[C16_7]] : f32
// CHECK: %[[V16:.*]] = arith.addf %[[V15]], %[[SHUFFLE7]] : f32
// CHECK-DAG: %[[C16_8:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[C8_2:.*]] = arith.constant 8 : i32
// CHECK: %[[SHUFFLE8:.*]], %{{.*}} = gpu.shuffle xor %[[V16]], %[[C8_2]], %[[C16_8]] : f32
// CHECK: %[[V17:.*]] = arith.addf %[[V16]], %[[SHUFFLE8]] : f32
// CHECK: %[[V18:.*]] = arith.addf %[[V17]], %[[V12]] : f32
// CHECK: %[[V19:.*]] = vector.insert %[[V18]], %[[V9]] [1] : f32 into vector<2xf32>
gpu.func @vector_multi_reduction_dim0_distributed_dim0_reduction(%laneid: index) {
  %c0 = arith.constant 0 : index
  %src = arith.constant dense<0.0> : vector<16x2xf32>
  %acc = arith.constant dense<0.0>  : vector<2xf32>
  %1 = vector.multi_reduction <add>, %src, %acc
      [0] : vector<16x2xf32> to vector<2xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>, dims = [0]>
    }> : vector<2xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_dim1_distributed_dim0_reduction
// CHECK-DAG:     %[[SRC:.*]] = arith.constant dense<0.000000e+00> : vector<4x1xf32>
// CHECK-DAG:     %[[ACC:.*]] = arith.constant dense<0.000000e+00> : vector<1xf32>
// CHECK:         %[[SLICE:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0], sizes = [4, 1], strides = [1, 1] : vector<4x1xf32> to vector<4x1xf32>
// CHECK:         %[[FLAT:.*]] = vector.shape_cast %[[SLICE]] : vector<4x1xf32> to vector<4xf32>
// CHECK:         %[[ACC_EL:.*]] = vector.extract %[[ACC]][0] : f32 from vector<1xf32>
// CHECK:         %[[RED:.*]] = vector.reduction <add>, %[[FLAT]], %[[ACC_EL]] : vector<4xf32> into f32
// CHECK:         vector.insert %[[RED]], %{{.*}} [0] : f32 into vector<1xf32>
// CHECK:         gpu.return
gpu.func @vector_multi_reduction_dim1_distributed_dim0_reduction(%laneid: index) {
  %c0 = arith.constant 0 : index
  %src = arith.constant dense<0.0>  : vector<4x16xf32>
  %acc = arith.constant dense<0.0>  : vector<16xf32>
  %1 = vector.multi_reduction <add>, %src, %acc
      [0] : vector<4x16xf32> to vector<16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>
    }> : vector<16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_dim0_distributed_dim1_reduction
// CHECK-DAG:     %[[SRC:.*]] = arith.constant dense<0.000000e+00> : vector<1x12xf32>
// CHECK-DAG:     %[[ACC:.*]] = arith.constant dense<0.000000e+00> : vector<1xf32>
// CHECK:         %[[SLICE:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0], sizes = [1, 12], strides = [1, 1] : vector<1x12xf32> to vector<1x12xf32>
// CHECK:         %[[FLAT:.*]] = vector.shape_cast %[[SLICE]] : vector<1x12xf32> to vector<12xf32>
// CHECK:         %[[ACC_EL:.*]] = vector.extract %[[ACC]][0] : f32 from vector<1xf32>
// CHECK:         %[[RED:.*]] = vector.reduction <add>, %[[FLAT]], %[[ACC_EL]] : vector<12xf32> into f32
// CHECK:         vector.insert %[[RED]], %{{.*}} [0] : f32 into vector<1xf32>
// CHECK:         gpu.return
gpu.func @vector_multi_reduction_dim0_distributed_dim1_reduction(%laneid: index) {
  %c0 = arith.constant 0 : index
  %src = arith.constant dense<0.0>  : vector<16x12xf32>
  %acc = arith.constant dense<0.0>  : vector<16xf32>
  %1 = vector.multi_reduction <add>, %src, %acc
      [1] : vector<16x12xf32> to vector<16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>, dims = [1]>
    }> : vector<16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_transpose
// CHECK:         %[[SRC:.*]] = "test.some_op"()
// CHECK:         %[[CAST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<16x2xf32> to vector<1x2xf32>
// CHECK-NEXT:    %[[T:.*]] = vector.transpose %[[CAST]], [1, 0] : vector<1x2xf32> to vector<2x1xf32>
// CHECK-NEXT:    gpu.return
gpu.func @vector_transpose() {
  %cst = "test.some_op"()
    : () -> (vector<16x2xf32>)
  %transpose = vector.transpose %cst, [1, 0]
    : vector<16x2xf32> to vector<2x16xf32>
  %transpose2 = xegpu.convert_layout %transpose
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<2x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_bitcast
// CHECK:         %[[SRC:.*]] = "test.some_op"()
// CHECK:         %[[CAST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<4x32xi8> to vector<4x2xi8>
// CHECK-NEXT:    %[[BC:.*]] = vector.bitcast %[[CAST]] : vector<4x2xi8> to vector<4x1xi16>
// CHECK-NEXT:    gpu.return
gpu.func @vector_bitcast() {
  %cst = "test.some_op"() : () -> (vector<4x32xi8>)
  %bitcast = vector.bitcast %cst : vector<4x32xi8> to vector<4x16xi16>
  %anchor = xegpu.convert_layout %bitcast
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<4x16xi16>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_1d
//  CHECK-SAME: (%[[M0:.*]]: index)
//       CHECK:   %[[LANE:.*]] = gpu.lane_id
//       CHECK:   %[[K0:.*]] = arith.constant dense<0> : vector<1xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[M0]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<1xindex>
//       CHECK:   %[[MASK:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<1xindex>
//   CHECK-NOT:   vector.shape_cast
//       CHECK:   gpu.return
gpu.func @create_mask_1d(%m0: index) {
  %mask = vector.create_mask %m0
    : vector<16xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
    }> : vector<16xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @constant_mask_1d
//       CHECK:   %[[C4:.*]] = arith.constant 4 : index
//       CHECK:   %[[LANE:.*]] = gpu.lane_id
//       CHECK:   %[[K0:.*]] = arith.constant dense<0> : vector<1xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[C4]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<1xindex>
//       CHECK:   %[[MASK:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<1xindex>
//       CHECK:   gpu.return
gpu.func @constant_mask_1d() {
  %mask = vector.constant_mask [4]
    : vector<16xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
    }> : vector<16xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_1d_multi_unit
//  CHECK-SAME: (%[[M0:.*]]: index)
//       CHECK:   %[[K0:.*]] = arith.constant dense<[0, 4, 8, 12]> : vector<4xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[M0]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<4xindex>
//       CHECK:   %[[MASK:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<4xindex>
//       CHECK:   gpu.return
gpu.func @create_mask_1d_multi_unit(%m0: index) {
  %mask = vector.create_mask %m0
    : vector<16xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [4], lane_data = [1]>
    }> : vector<16xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_1d_lane_data
//  CHECK-SAME: (%[[M0:.*]]: index)
//       CHECK:   %[[K0:.*]] = arith.constant dense<[0, 1, 2, 3, 8, 9, 10, 11]> : vector<8xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[M0]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<8xindex>
//       CHECK:   %[[MASK:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<8xindex>
//       CHECK:   gpu.return
gpu.func @create_mask_1d_lane_data(%m0: index) {
  %mask = vector.create_mask %m0
    : vector<16xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [2], lane_data = [4]>
    }> : vector<16xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_2d
//  CHECK-SAME: (%[[M0:.*]]: index, %[[M1:.*]]: index)
//       CHECK:   %[[K0:.*]] = arith.constant dense<0> : vector<2xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[M0]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<2xindex>
//       CHECK:   %[[P0:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<2xindex>
//       CHECK:   %[[K1:.*]] = arith.constant dense<[0, 2]> : vector<2xindex>
//       CHECK:   %[[LEN1:.*]] = arith.subi %[[M1]], %{{.*}} : index
//       CHECK:   %[[EXT1:.*]] = vector.broadcast %[[LEN1]] : index to vector<2xindex>
//       CHECK:   %[[P1:.*]] = arith.cmpi slt, %[[K1]], %[[EXT1]] : vector<2xindex>
//       CHECK:   %[[AND:.*]] = arith.andi %[[P0]], %[[P1]] : vector<2xi1>
//       CHECK:   %[[MASK:.*]] = vector.shape_cast %[[AND]] : vector<2xi1> to vector<1x2xi1>
//       CHECK:   gpu.return
gpu.func @create_mask_2d(%m0: index, %m1: index) {
  %mask = vector.create_mask %m0, %m1
    : vector<8x4xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 1]>
    }> : vector<8x4xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @constant_mask_2d
//       CHECK:   %[[C2:.*]] = arith.constant 2 : index
//       CHECK:   %[[C3:.*]] = arith.constant 3 : index
//       CHECK:   %[[K0:.*]] = arith.constant dense<0> : vector<2xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[C2]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<2xindex>
//       CHECK:   %[[P0:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<2xindex>
//       CHECK:   %[[K1:.*]] = arith.constant dense<[0, 2]> : vector<2xindex>
//       CHECK:   %[[LEN1:.*]] = arith.subi %[[C3]], %{{.*}} : index
//       CHECK:   %[[EXT1:.*]] = vector.broadcast %[[LEN1]] : index to vector<2xindex>
//       CHECK:   %[[P1:.*]] = arith.cmpi slt, %[[K1]], %[[EXT1]] : vector<2xindex>
//       CHECK:   %[[AND:.*]] = arith.andi %[[P0]], %[[P1]] : vector<2xi1>
//       CHECK:   %[[MASK:.*]] = vector.shape_cast %[[AND]] : vector<2xi1> to vector<1x2xi1>
//       CHECK:   gpu.return
gpu.func @constant_mask_2d() {
  %mask = vector.constant_mask [2, 3]
    : vector<8x4xi1>
      %mask_cl = xegpu.convert_layout %mask
        <{
          target_layout = #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 1]>
        }> : vector<8x4xi1>
      gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_2d_lane_data
//  CHECK-SAME: (%[[M0:.*]]: index, %[[M1:.*]]: index)
//       CHECK:   %[[K0:.*]] = arith.constant dense<[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]> : vector<16xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[M0]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<16xindex>
//       CHECK:   %[[P0:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<16xindex>
//       CHECK:   %[[K1:.*]] = arith.constant dense<[0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16]> : vector<16xindex>
//       CHECK:   %[[LEN1:.*]] = arith.subi %[[M1]], %{{.*}} : index
//       CHECK:   %[[EXT1:.*]] = vector.broadcast %[[LEN1]] : index to vector<16xindex>
//       CHECK:   %[[P1:.*]] = arith.cmpi slt, %[[K1]], %[[EXT1]] : vector<16xindex>
//       CHECK:   %[[AND:.*]] = arith.andi %[[P0]], %[[P1]] : vector<16xi1>
//       CHECK:   %[[MASK:.*]] = vector.shape_cast %[[AND]] : vector<16xi1> to vector<8x2xi1>
//       CHECK:   gpu.return
gpu.func @create_mask_2d_lane_data(%m0: index, %m1: index) {
  %mask = vector.create_mask %m0, %m1
    : vector<8x32xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>
    }> : vector<8x32xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_3d
//  CHECK-SAME: (%[[M0:.*]]: index, %[[M1:.*]]: index, %[[M2:.*]]: index)
//       CHECK:   %[[K0:.*]] = arith.constant dense<[0, 0, 0, 0, 1, 1, 1, 1]> : vector<8xindex>
//       CHECK:   %[[LEN0:.*]] = arith.subi %[[M0]], %{{.*}} : index
//       CHECK:   %[[EXT0:.*]] = vector.broadcast %[[LEN0]] : index to vector<8xindex>
//       CHECK:   %[[P0:.*]] = arith.cmpi slt, %[[K0]], %[[EXT0]] : vector<8xindex>
//       CHECK:   %[[K1:.*]] = arith.constant dense<[0, 2, 4, 6, 0, 2, 4, 6]> : vector<8xindex>
//       CHECK:   %[[LEN1:.*]] = arith.subi %[[M1]], %{{.*}} : index
//       CHECK:   %[[EXT1:.*]] = vector.broadcast %[[LEN1]] : index to vector<8xindex>
//       CHECK:   %[[P1:.*]] = arith.cmpi slt, %[[K1]], %[[EXT1]] : vector<8xindex>
//       CHECK:   %[[AND0:.*]] = arith.andi %[[P0]], %[[P1]] : vector<8xi1>
//       CHECK:   %[[K2:.*]] = arith.constant dense<0> : vector<8xindex>
//       CHECK:   %[[LEN2:.*]] = arith.subi %[[M2]], %{{.*}} : index
//       CHECK:   %[[EXT2:.*]] = vector.broadcast %[[LEN2]] : index to vector<8xindex>
//       CHECK:   %[[P2:.*]] = arith.cmpi slt, %[[K2]], %[[EXT2]] : vector<8xindex>
//       CHECK:   %[[AND1:.*]] = arith.andi %[[AND0]], %[[P2]] : vector<8xi1>
//       CHECK:   %[[MASK:.*]] = vector.shape_cast %[[AND1]] : vector<8xi1> to vector<2x4x1xi1>
//       CHECK:   gpu.return
gpu.func @create_mask_3d(%m0: index, %m1: index, %m2: index) {
  %mask = vector.create_mask %m0, %m1, %m2
    : vector<2x8x8xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 2, 8], lane_data = [1, 1, 1]>
    }> : vector<2x8x8xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @constant_mask_2d_saturated_dim
//       CHECK:   %[[C3:.*]] = arith.constant 3 : index
//   CHECK-NOT:   arith.cmpi
//       CHECK:   %[[K1:.*]] = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xindex>
//       CHECK:   %[[LEN1:.*]] = arith.subi %[[C3]], %{{.*}} : index
//       CHECK:   %[[EXT1:.*]] = vector.broadcast %[[LEN1]] : index to vector<8xindex>
//       CHECK:   %[[MASK:.*]] = arith.cmpi slt, %[[K1]], %[[EXT1]] : vector<8xindex>
//   CHECK-NOT:   arith.andi
//       CHECK:   vector.shape_cast %[[MASK]] : vector<8xi1> to vector<1x8xi1>
//       CHECK:   gpu.return
gpu.func @constant_mask_2d_saturated_dim() {
  %mask = vector.constant_mask [16, 3]
    : vector<16x8xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>
    }> : vector<16x8xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_2d_saturated_distributed_dim
//  CHECK-SAME: (%[[M1:.*]]: index)
//   CHECK-NOT:   arith.cmpi
//       CHECK:   %[[K1:.*]] = arith.constant dense<[0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16]> : vector<16xindex>
//       CHECK:   %[[LEN1:.*]] = arith.subi %[[M1]], %{{.*}} : index
//       CHECK:   %[[EXT1:.*]] = vector.broadcast %[[LEN1]] : index to vector<16xindex>
//       CHECK:   %[[MASK:.*]] = arith.cmpi slt, %[[K1]], %[[EXT1]] : vector<16xindex>
//   CHECK-NOT:   arith.andi
//       CHECK:   vector.shape_cast %[[MASK]] : vector<16xi1> to vector<8x2xi1>
//       CHECK:   gpu.return
gpu.func @create_mask_2d_saturated_distributed_dim(%m1: index) {
  %c8 = arith.constant 8 : index
  %mask = vector.create_mask %c8, %m1
    : vector<8x32xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>
    }> : vector<8x32xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @create_mask_2d_all_dims_saturated
//   CHECK-NOT:   arith.cmpi
//   CHECK-NOT:   vector.shape_cast
//       CHECK:   %[[MASK:.*]] = arith.constant dense<true> : vector<1x8xi1>
//   CHECK-NOT:   arith.cmpi
//       CHECK:   gpu.return
gpu.func @create_mask_2d_all_dims_saturated() {
  %c16 = arith.constant 16 : index
  %c8 = arith.constant 8 : index
  %mask = vector.create_mask %c16, %c8
    : vector<16x8xi1>
  %mask_cl = xegpu.convert_layout %mask
    <{
      target_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>
    }> : vector<16x8xi1>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_3d_leading_unit_dim_lane_local
// CHECK-DAG:     %[[SRC:.*]] = arith.constant dense<0.000000e+00> : vector<1x16x2xf32>
// CHECK-DAG:     %[[ACC:.*]] = arith.constant dense<0.000000e+00> : vector<1x2xf32>
// CHECK:         %[[S0:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0, 0], sizes = [1, 16, 1], strides = [1, 1, 1] : vector<1x16x2xf32> to vector<1x16x1xf32>
// CHECK:         %[[F0:.*]] = vector.shape_cast %[[S0]] : vector<1x16x1xf32> to vector<16xf32>
// CHECK:         %[[A0:.*]] = vector.extract %[[ACC]][0, 0] : f32 from vector<1x2xf32>
// CHECK:         %[[R0:.*]] = vector.reduction <add>, %[[F0]], %[[A0]] : vector<16xf32> into f32
// CHECK:         %[[I0:.*]] = vector.insert %[[R0]], %{{.*}} [0, 0] : f32 into vector<1x2xf32>
// CHECK:         %[[S1:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0, 1], sizes = [1, 16, 1], strides = [1, 1, 1] : vector<1x16x2xf32> to vector<1x16x1xf32>
// CHECK:         %[[F1:.*]] = vector.shape_cast %[[S1]] : vector<1x16x1xf32> to vector<16xf32>
// CHECK:         %[[A1:.*]] = vector.extract %[[ACC]][0, 1] : f32 from vector<1x2xf32>
// CHECK:         %[[R1:.*]] = vector.reduction <add>, %[[F1]], %[[A1]] : vector<16xf32> into f32
// CHECK:         vector.insert %[[R1]], %[[I0]] [0, 1] : f32 into vector<1x2xf32>
// CHECK:         gpu.return
gpu.func @vector_multi_reduction_3d_leading_unit_dim_lane_local() {
    %src = arith.constant dense<0.0>  : vector<1x16x32xf32>
    %acc = arith.constant dense<0.0>  : vector<1x32xf32>
    %1 = vector.multi_reduction <add>, %src, %acc
      [1] : vector<1x16x32xf32> to vector<1x32xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [1]>
    }> : vector<1x32xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_3d_leading_unit_dim_cross_lane
// CHECK-DAG:     %[[SRC:.*]] = arith.constant dense<0.000000e+00> : vector<1x1x2xf32>
// CHECK-DAG:     %[[ACC:.*]] = arith.constant dense<0.000000e+00> : vector<1x2xf32>
// CHECK:         vector.extract_strided_slice %[[SRC]]
// CHECK-SAME:      offsets = [0, 0, 0], sizes = [1, 1, 1], strides = [1, 1, 1]
// CHECK:         %[[ACC0:.*]] = vector.extract %[[ACC]][0, 0] : f32 from vector<1x2xf32>
// CHECK:         vector.reduction <add>, %{{.*}} : vector<1xf32> into f32
// CHECK-COUNT-4: gpu.shuffle xor %{{.*}} : f32
// CHECK:         %[[WITH_ACC0:.*]] = arith.addf %{{.*}}, %[[ACC0]] : f32
// CHECK:         %[[INS0:.*]] = vector.insert %[[WITH_ACC0]], %{{.*}} [0, 0] : f32 into vector<1x2xf32>
// CHECK:         vector.extract_strided_slice %[[SRC]]
// CHECK-SAME:      offsets = [0, 0, 1], sizes = [1, 1, 1], strides = [1, 1, 1]
// CHECK:         %[[ACC1:.*]] = vector.extract %[[ACC]][0, 1] : f32 from vector<1x2xf32>
// CHECK:         vector.reduction <add>, %{{.*}} : vector<1xf32> into f32
// CHECK-COUNT-4: gpu.shuffle xor %{{.*}} : f32
// CHECK:         %[[WITH_ACC1:.*]] = arith.addf %{{.*}}, %[[ACC1]] : f32
// CHECK:         vector.insert %[[WITH_ACC1]], %[[INS0]] [0, 1] : f32 into vector<1x2xf32>
// CHECK:         gpu.return
gpu.func @vector_multi_reduction_3d_leading_unit_dim_cross_lane() {
    %src = arith.constant dense<0.0>  : vector<1x16x2xf32>
    %acc = arith.constant dense<0.0>  : vector<1x2xf32>
    %1 = vector.multi_reduction <add>, %src, %acc
      [1] : vector<1x16x2xf32> to vector<1x2xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16, 1], lane_data = [1, 1, 1]>, dims = [1]>
    }> : vector<1x2xf32>
  gpu.return
}

// lane_data packs all 16 reduced elements of dim1 into a single lane and
// lane_layout is 1 everywhere, so the reduction is lane-local and must lower to
// a plain vector.reduction.
// CHECK-LABEL: gpu.func @vector_multi_reduction_3d_packed_lane_data_lane_local
// CHECK:         %[[F0:.*]] = vector.shape_cast %{{.*}} : vector<1x16x1xf32> to vector<16xf32>
// CHECK:         %[[A0:.*]] = vector.extract %{{.*}}[0, 0] : f32 from vector<1x1xf32>
// CHECK:         %[[R0:.*]] = vector.reduction <add>, %[[F0]], %[[A0]] : vector<16xf32> into f32
// CHECK:         vector.insert %[[R0]], %{{.*}} [0, 0] : f32 into vector<1x1xf32>
// CHECK-NOT:     gpu.shuffle
// CHECK:         gpu.return
gpu.func @vector_multi_reduction_3d_packed_lane_data_lane_local() {
    %src = arith.constant dense<0.0>  : vector<1x16x1xf32>
    %acc = arith.constant dense<0.0>  : vector<1x1xf32>
    %1 = vector.multi_reduction <add>, %src, %acc
      [1] : vector<1x16x1xf32> to vector<1x1xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 1, 1], lane_data = [1, 16, 1]>, dims = [1]>
    }> : vector<1x1xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_from_2d
// CHECK: %[[EXT:.*]] = vector.extract %{{.*}}[0] : vector<1xf32> from vector<4x1xf32>
gpu.func @vector_extract_from_2d() {
  %src = "test.some_op"() : () -> vector<4x16xf32>
  %0 = vector.extract %src[0]
    : vector<16xf32> from vector<4x16xf32>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
    }> : vector<16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_from_2d_offset2
// CHECK: %[[EXT:.*]] = vector.extract %{{.*}}[2] : vector<1xf32> from vector<8x1xf32>
gpu.func @vector_extract_from_2d_offset2() {
  %src = "test.some_op"()
    : () -> vector<8x16xf32>
  %0 = vector.extract %src[2]
    : vector<16xf32> from vector<8x16xf32>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
    }> : vector<16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_into_2d
// CHECK: %[[INS:.*]] = vector.insert %{{.*}}, %{{.*}}[0] : vector<1xf32> into vector<4x1xf32>
gpu.func @vector_insert_into_2d() {
  %val = "test.some_op"()
    : () -> vector<16xf32>
  %dst = "test.some_op"()
    : () -> vector<4x16xf32>
  %0 = vector.insert %val, %dst[0]
    : vector<16xf32> into vector<4x16xf32>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<4x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_into_2d_offset2
// CHECK: %[[INS:.*]] = vector.insert %{{.*}}, %{{.*}}[2] : vector<1xf32> into vector<8x1xf32>
gpu.func @vector_insert_into_2d_offset2() {
  %val = "test.some_op"()
    : () -> vector<16xf32>
  %dst = "test.some_op"()
    : () -> vector<8x16xf32>
  %0 = vector.insert %val, %dst[2]
    : vector<16xf32> into vector<8x16xf32>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_strided_slice_distributed_dim_fully_extracted
// CHECK: %[[ESS:.*]] = vector.extract_strided_slice %{{.*}} offsets = [8, 0], sizes = [8, 1], strides = [1, 1] : vector<24x1xf32> to vector<8x1xf32>
gpu.func @vector_extract_strided_slice_distributed_dim_fully_extracted() {
  %0 = "test.some_op"()
    : () -> vector<24x16xf32>
  %1 = vector.extract_strided_slice %0 offsets = [8, 0], sizes = [8, 16], strides = [1, 1]
    : vector<24x16xf32> to vector<8x16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_strided_slice_inner_distributed
// CHECK: %[[ESS:.*]] = vector.extract_strided_slice %{{.*}} offsets = [8, 3], sizes = [8, 1], strides = [1, 1] : vector<24x4xf32> to vector<8x1xf32>
gpu.func @vector_extract_strided_slice_inner_distributed() {
  %0 = "test.some_op"()
    : () -> vector<24x64xf32>
  %1 = vector.extract_strided_slice %0 offsets = [8, 48], sizes = [8, 16], strides = [1, 1]
    : vector<24x64xf32> to vector<8x16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_strided_slice_outer_distributed
// CHECK: %[[ESS:.*]] = vector.extract_strided_slice %{{.*}} offsets = [1, 0], sizes = [1, 16], strides = [1, 1] : vector<2x16xf32> to vector<1x16xf32>
gpu.func @vector_extract_strided_slice_outer_distributed() {
  %0 = "test.some_op"()
    : () -> vector<32x16xf32>
  %1 = vector.extract_strided_slice %0 offsets = [16], sizes = [16], strides = [1]
    : vector<32x16xf32> to vector<16x16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>
    }> : vector<16x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_strided_slice_1d
// CHECK: %[[ESS:.*]] = vector.extract_strided_slice %{{.*}} offsets = [1], sizes = [2], strides = [1] : vector<4xf32> to vector<2xf32>
gpu.func @vector_extract_strided_slice_1d() {
  %0 = "test.some_op"()
    : () -> vector<64xf32>
  %1 = vector.extract_strided_slice %0 offsets = [16], sizes = [32], strides = [1]
    : vector<64xf32> to vector<32xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
    }> : vector<32xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_extract_strided_slice_partial_offsets
// CHECK: %[[ESS:.*]] = vector.extract_strided_slice %{{.*}} offsets = [8, 0], sizes = [8, 1], strides = [1, 1] : vector<24x1xf32> to vector<8x1xf32>
gpu.func @vector_extract_strided_slice_partial_offsets() {
  %0 = "test.some_op"()
    : () -> vector<24x16xf32>
  %1 = vector.extract_strided_slice %0 offsets = [8], sizes = [8], strides = [1]
    : vector<24x16xf32> to vector<8x16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x16xf32>
  gpu.return
}

// Only 8 of the subgroup's lanes split dim 1, so that dim's size and offset are
// rescaled by 8 rather than by the subgroup size.
// CHECK-LABEL: gpu.func @vector_extract_strided_slice_lane_count_below_subgroup_size
// CHECK: %[[ESS:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 2], sizes = [4, 2], strides = [1, 1] : vector<8x4xf32> to vector<4x2xf32>
gpu.func @vector_extract_strided_slice_lane_count_below_subgroup_size() {
  %0 = "test.some_op"()
    : () -> vector<8x32xf32>
  %1 = vector.extract_strided_slice %0 offsets = [2, 16], sizes = [4, 16], strides = [1, 1]
    : vector<8x32xf32> to vector<4x16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 8], lane_data = [1, 1]>
    }> : vector<4x16xf32>
  gpu.return
}

// A convert_layout that only repacks lane_data along the non-distributed outer
// dimension (from [4, 1] to [1, 1] with order = [1, 0]), keeping lane_layout
// unchanged, folds to its source when consumed by exactly 4 (== outer
// lane_data) extract_strided_slice ops. After distribution both layouts yield
// the same per-lane vector, so the convert is redundant and the slices operate
// directly on the distributed source.
// CHECK-LABEL: gpu.func @convert_layout_repack_lane_data
// CHECK-NOT:     xegpu.convert_layout
// CHECK:         %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<32x16xi8> to vector<32x1xi8>
// CHECK:         vector.extract_strided_slice %[[SRC]] offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<32x1xi8> to vector<8x1xi8>
// CHECK:         vector.extract_strided_slice %[[SRC]] offsets = [8, 0], sizes = [8, 1], strides = [1, 1] : vector<32x1xi8> to vector<8x1xi8>
// CHECK:         vector.extract_strided_slice %[[SRC]] offsets = [16, 0], sizes = [8, 1], strides = [1, 1] : vector<32x1xi8> to vector<8x1xi8>
// CHECK:         vector.extract_strided_slice %[[SRC]] offsets = [24, 0], sizes = [8, 1], strides = [1, 1] : vector<32x1xi8> to vector<8x1xi8>
gpu.func @convert_layout_repack_lane_data() {
  %src = "test.some_op"() : () -> vector<32x16xi8>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [4, 1]>,
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1], order = [1, 0]>
    }> : vector<32x16xi8>
  %s0 = vector.extract_strided_slice %cvt
    offsets = [0, 0], sizes = [8, 16], strides = [1, 1]
    : vector<32x16xi8> to vector<8x16xi8>
  %s1 = vector.extract_strided_slice %cvt
    offsets = [8, 0], sizes = [8, 16], strides = [1, 1]
    : vector<32x16xi8> to vector<8x16xi8>
  %s2 = vector.extract_strided_slice %cvt
    offsets = [16, 0], sizes = [8, 16], strides = [1, 1]
    : vector<32x16xi8> to vector<8x16xi8>
  %s3 = vector.extract_strided_slice %cvt
    offsets = [24, 0], sizes = [8, 16], strides = [1, 1]
    : vector<32x16xi8> to vector<8x16xi8>
  %a0 = xegpu.convert_layout %s0
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1], order = [1, 0]>
    }> : vector<8x16xi8>
  %a1 = xegpu.convert_layout %s1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1], order = [1, 0]>
    }> : vector<8x16xi8>
  %a2 = xegpu.convert_layout %s2
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1], order = [1, 0]>
    }> : vector<8x16xi8>
  %a3 = xegpu.convert_layout %s3
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1], order = [1, 0]>
    }> : vector<8x16xi8>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_strided_slice_distributed_dim_fully_inserted
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [24, 0], strides = [1, 1] : vector<16x1xf32> into vector<64x1xf32>
gpu.func @vector_insert_strided_slice_distributed_dim_fully_inserted() {
  %0 = "test.some_op"()
    : () -> vector<16x16xf32>
  %1 = "test.some_op"()
    : () -> vector<64x16xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [24, 0], strides = [1, 1]
    : vector<16x16xf32> into vector<64x16xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<64x16xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_strided_slice_inner_distributed
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [24, 1], strides = [1, 1] : vector<16x1xf32> into vector<64x2xf32>
gpu.func @vector_insert_strided_slice_inner_distributed() {
  %0 = "test.some_op"()
    : () -> vector<16x16xf32>
  %1 = "test.some_op"()
    : () -> vector<64x32xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [24, 16], strides = [1, 1]
    : vector<16x16xf32> into vector<64x32xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<64x32xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_strided_slice_inner_partial_lanes
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [3, 0], strides = [1, 1] : vector<1x1xf32> into vector<16x1xf32>
gpu.func @vector_insert_strided_slice_inner_partial_lanes() {
  %0 = "test.some_op"()
    : () -> vector<1x2xf32>
  %1 = "test.some_op"()
    : () -> vector<16x2xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [3, 0], strides = [1, 1]
    : vector<1x2xf32> into vector<16x2xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 2], lane_data = [1, 1]>
    }> : vector<16x2xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_strided_slice_outer_distributed
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 4], strides = [1, 1] : vector<1x16xf32> into vector<3x32xf32>
gpu.func @vector_insert_strided_slice_outer_distributed() {
  %0 = "test.some_op"()
    : () -> vector<16x16xf32>
  %1 = "test.some_op"()
    : () -> vector<48x32xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [32, 4], strides = [1, 1]
    : vector<16x16xf32> into vector<48x32xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>
    }> : vector<48x32xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_strided_slice_1d
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [1], strides = [1] : vector<1xf32> into vector<3xf32>
gpu.func @vector_insert_strided_slice_1d() {
  %0 = "test.some_op"()
    : () -> vector<16xf32>
  %1 = "test.some_op"()
    : () -> vector<48xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [16], strides = [1]
    : vector<16xf32> into vector<48xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>
    }> : vector<48xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_insert_strided_slice_different_ranks
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [13, 0], strides = [1] : vector<1xf32> into vector<64x1xf32>
gpu.func @vector_insert_strided_slice_different_ranks() {
  %0 = "test.some_op"()
    : () -> vector<16xf32>
  %1 = "test.some_op"()
    : () -> vector<64x16xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [13, 0], strides = [1]
    : vector<16xf32> into vector<64x16xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<64x16xf32>
  gpu.return
}

// The lane-distributed dim (dim 1) is size 1 in the source and thus broadcast
// across the lanes of that dim; the insert happens on dim 0 only, so the
// distributed shapes are unchanged.
// CHECK-LABEL: gpu.func @vector_insert_strided_slice_lane_broadcast_dim
// CHECK: %[[ISS:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<1x1xf32> into vector<8x1xf32>
gpu.func @vector_insert_strided_slice_lane_broadcast_dim() {
  %0 = "test.some_op"()
    : () -> vector<1x1xf32>
  %1 = "test.some_op"()
    : () -> vector<8x1xf32>
  %2 = vector.insert_strided_slice %0, %1 offsets = [0, 0], strides = [1, 1]
    : vector<1x1xf32> into vector<8x1xf32>
  %cl2 = xegpu.convert_layout %2
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x1xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @convert_layout_removed_when_compatible
// CHECK-NOT: xegpu.convert_layout
gpu.func @convert_layout_removed_when_compatible() {
  %0 = "test.some_op"()
    : () -> vector<16xf32>
  %2 = "test.some_op"()
    : () -> vector<1xf32>
  %1 = xegpu.convert_layout %0
    <{input_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>,
    target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>}>
    : vector<16xf32>
  %3 = xegpu.convert_layout %2
    <{input_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>,
    target_layout = #xegpu.layout<lane_layout = [1], lane_data = [1]>}>
    : vector<1xf32>
  %4 = xegpu.convert_layout %3
    <{input_layout = #xegpu.layout<lane_layout = [1], lane_data = [1]>,
    target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [0, 1]>}>
    : vector<1xf32>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @convert_layout_scalar
// CHECK-NOT: xegpu.convert_layout
gpu.func @convert_layout_scalar() {
  %0 = "test.some_op"() : () -> f32
  %1 = xegpu.convert_layout %0
    <{target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16], lane_data = [1]>, dims = [0]>}>
    : f32
  "test.some_use"(%1) : (f32) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @convert_layout_repack_innermost_lane_data
// CHECK-NOT:     xegpu.convert_layout
// CHECK:         %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<1x64xbf16> to vector<1x4xbf16>
// CHECK:         %[[F:.*]] = vector.shape_cast %[[SRC]] : vector<1x4xbf16> to vector<4xbf16>
// CHECK:         %[[S0:.*]] = xegpu.lane_shuffle %[[F]] pack : vector<4xbf16>
// CHECK:         vector.shape_cast %[[S0]] : vector<4xbf16> to vector<1x4xbf16>
gpu.func @convert_layout_repack_innermost_lane_data() {
  %src = "test.some_op"() : () -> vector<1x64xbf16>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 4]>
    }> : vector<1x64xbf16>
  "test.some_use"(%cvt) : (vector<1x64xbf16>) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @convert_layout_repack_innermost_lane_data_1d
// CHECK-NOT:     xegpu.convert_layout
// CHECK:         %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<64xbf16> to vector<4xbf16>
// CHECK:         xegpu.lane_shuffle %[[SRC]] pack : vector<4xbf16>
gpu.func @convert_layout_repack_innermost_lane_data_1d() {
  %src = "test.some_op"() : () -> vector<64xbf16>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>,
      target_layout = #xegpu.layout<lane_layout = [16], lane_data = [4]>
    }> : vector<64xbf16>
  "test.some_use"(%cvt) : (vector<64xbf16>) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @convert_layout_repack_second_innermost_lane_data
// CHECK-NOT:     xegpu.convert_layout
// CHECK:         %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<64x4xbf16> to vector<4x4xbf16>
// CHECK:         %[[SL0:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0], sizes = [4, 1], strides = [1, 1] : vector<4x4xbf16> to vector<4x1xbf16>
// CHECK:         %[[F0:.*]] = vector.shape_cast %[[SL0]] : vector<4x1xbf16> to vector<4xbf16>
// CHECK:         %[[S0:.*]] = xegpu.lane_shuffle %[[F0]] unpack : vector<4xbf16>
// CHECK:         %[[C0:.*]] = vector.shape_cast %[[S0]] : vector<4xbf16> to vector<4x1xbf16>
// CHECK:         vector.insert_strided_slice %[[C0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<4x1xbf16> into vector<4x4xbf16>
// CHECK-COUNT-3: xegpu.lane_shuffle %{{.*}} unpack : vector<4xbf16>
gpu.func @convert_layout_repack_second_innermost_lane_data() {
  %src = "test.some_op"() : () -> vector<64x4xbf16>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [4, 1]>,
      target_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>
    }> : vector<64x4xbf16>
  "test.some_use"(%cvt) : (vector<64x4xbf16>) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @convert_layout_repack_innermost_lane_data_3d
// CHECK-NOT:     xegpu.convert_layout
// CHECK:         %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<1x1x64xbf16> to vector<1x1x4xbf16>
// CHECK:         %[[F:.*]] = vector.shape_cast %[[SRC]] : vector<1x1x4xbf16> to vector<4xbf16>
// CHECK:         %[[S0:.*]] = xegpu.lane_shuffle %[[F]] pack : vector<4xbf16>
// CHECK:         vector.shape_cast %[[S0]] : vector<4xbf16> to vector<1x1x4xbf16>
gpu.func @convert_layout_repack_innermost_lane_data_3d() {
  %src = "test.some_op"() : () -> vector<1x1x64xbf16>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 4]>
    }> : vector<1x1x64xbf16>
  "test.some_use"(%cvt) : (vector<1x1x64xbf16>) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL:     gpu.func @convert_layout_via_slm_lane_layout
// CHECK-NOT:         xegpu.convert_layout
// CHECK:             %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<16x16xf32> to vector<16x1xf32>
// CHECK:             %[[SLM:.*]] = memref.alloca() : memref<4096xi8, 3>
// CHECK:             %[[MD:.*]] = xegpu.create_mem_desc %[[SLM]] : memref<4096xi8, 3> -> !xegpu.mem_desc<64x16xf32>
// CHECK:             %[[SGID:.*]] = gpu.subgroup_id : index
// CHECK:             %[[ROWS:.*]] = arith.constant 16 : index
// CHECK:             %[[BASE:.*]] = arith.muli %[[SGID]], %[[ROWS]] : index
// CHECK:             gpu.lane_id
// CHECK-COUNT-16:    xegpu.store_matrix %{{.*}}, %[[MD]]{{\[}}%{{.*}}, %{{.*}}] : vector<1x1xf32>, !xegpu.mem_desc<64x16xf32>, index, index
// CHECK:             xegpu.fence memory_kind = slm, fence_scope = workgroup
// CHECK-COUNT-16:    xegpu.load_matrix %[[MD]]{{\[}}%{{.*}}, %{{.*}}] : !xegpu.mem_desc<64x16xf32>, index, index -> vector<1x1xf32>
// CHECK:             builtin.unrealized_conversion_cast %{{.*}} : vector<1x16xf32> to vector<16x16xf32>
gpu.func @convert_layout_via_slm_lane_layout() kernel attributes {known_block_size = array<i32: 64, 1, 1>} {
  %src = "test.some_op"() : () -> vector<16x16xf32>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>
    }> : vector<16x16xf32>
  "test.some_use"(%cvt) : (vector<16x16xf32>) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL:     gpu.func @convert_layout_via_slm_lane_data
// CHECK-NOT:         xegpu.convert_layout
// CHECK:             %[[SRC:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<1x2x32xbf16> to vector<1x1x4xbf16>
// CHECK:             %[[SLM:.*]] = memref.alloca() : memref<512xi8, 3>
// CHECK:             %[[MD:.*]] = xegpu.create_mem_desc %[[SLM]] : memref<512xi8, 3> -> !xegpu.mem_desc<4x2x32xbf16>
// CHECK:             gpu.subgroup_id : index
// CHECK:             xegpu.store_matrix %[[SRC]], %[[MD]]{{\[}}%{{.*}}, %{{.*}}, %{{.*}}] : vector<1x1x4xbf16>, !xegpu.mem_desc<4x2x32xbf16>, index, index, index
// CHECK:             xegpu.fence memory_kind = slm, fence_scope = workgroup
// CHECK-COUNT-4:     xegpu.load_matrix %[[MD]]{{\[}}%{{.*}}, %{{.*}}, %{{.*}}] : !xegpu.mem_desc<4x2x32xbf16>, index, index, index -> vector<1x1x1xbf16>
// CHECK:             builtin.unrealized_conversion_cast %{{.*}} : vector<1x1x4xbf16> to vector<1x2x32xbf16>
gpu.func @convert_layout_via_slm_lane_data() kernel attributes {known_block_size = array<i32: 64, 1, 1>} {
  %src = "test.some_op"() : () -> vector<1x2x32xbf16>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 2, 8], lane_data = [1, 1, 4]>,
      target_layout = #xegpu.layout<lane_layout = [1, 2, 8], lane_data = [1, 1, 1]>
    }> : vector<1x2x32xbf16>
  "test.some_use"(%cvt) : (vector<1x2x32xbf16>) -> ()
  gpu.return
}
}

// -----
// load_matrix and store_matrix with coordinate computation (offsets [0,0])
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @load_store_matrix_1
// CHECK-DAG: %[[LANE_ID1:.*]] = gpu.lane_id
// CHECK-DAG: %[[R1:.*]] = arith.remui %[[LANE_ID1]], %{{.*}} : index
// CHECK-DAG: %[[D1:.*]] = arith.divui %[[LANE_ID1]], %{{.*}} : index
// CHECK-DAG: %[[R2:.*]] = arith.remui %[[D1]], %{{.*}} : index
// CHECK-DAG: %[[ROW:.*]] = arith.remui %[[R2]], %{{.*}} : index
// CHECK-DAG: %[[COL:.*]] = arith.remui %[[R1]], %{{.*}} : index
// CHECK: %[[MAT:.*]] = xegpu.load_matrix %arg0[%[[ROW]], %[[COL]]] : !xegpu.mem_desc<32x32xf32>, index, index -> vector<1x1xf32>
// CHECK: %[[LANE_ID2:.*]] = gpu.lane_id
// CHECK: xegpu.store_matrix %[[MAT]], %arg0[%{{.*}}, %{{.*}}] : vector<1x1xf32>, !xegpu.mem_desc<32x32xf32>, index, index
gpu.func @load_store_matrix_1(%arg0: !xegpu.mem_desc<32x32xf32>) {
  %c0 = arith.constant 0 : index
  %1 = xegpu.load_matrix %arg0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [2, 8], lane_data = [1, 1]>}> : !xegpu.mem_desc<32x32xf32>, index, index -> vector<2x8xf32>
  xegpu.store_matrix %1, %arg0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [2, 8], lane_data = [1, 1]>}> : vector<2x8xf32>, !xegpu.mem_desc<32x32xf32>, index, index
  gpu.return
}
}

// -----
// load_matrix and store_matrix with non-zero offsets [0,1]
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @load_store_matrix_2
// CHECK-DAG: %[[LANE_ID1:.*]] = gpu.lane_id
// CHECK-DAG: %[[R1:.*]] = arith.remui %[[LANE_ID1]], %{{.*}} : index
// CHECK-DAG: %[[D1:.*]] = arith.divui %[[LANE_ID1]], %{{.*}} : index
// CHECK-DAG: %[[R2:.*]] = arith.remui %[[D1]], %{{.*}} : index
// CHECK-DAG: %[[MUL:.*]] = arith.muli %[[R2]], %{{.*}} : index
// CHECK-DAG: %[[ROW:.*]] = arith.remui %[[MUL]], %{{.*}} : index
// CHECK-DAG: %[[R3:.*]] = arith.remui %[[R1]], %{{.*}} : index
// CHECK-DAG: %[[ADD:.*]] = arith.addi %[[R3]], %{{.*}} : index
// CHECK: %[[MAT:.*]] = xegpu.load_matrix %arg0[%[[ROW]], %[[ADD]]] : !xegpu.mem_desc<32x32xf32>, index, index -> vector<2x1xf32>
// CHECK: %[[LANE_ID2:.*]] = gpu.lane_id
// CHECK: xegpu.store_matrix %[[MAT]], %arg0[%{{.*}}, %{{.*}}] : vector<2x1xf32>, !xegpu.mem_desc<32x32xf32>, index, index
gpu.func @load_store_matrix_2(%arg0: !xegpu.mem_desc<32x32xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %1 = xegpu.load_matrix %arg0[%c0, %c1] <{layout = #xegpu.layout<lane_layout = [4, 4], lane_data = [2, 1]>}> : !xegpu.mem_desc<32x32xf32>, index, index -> vector<8x4xf32>
  xegpu.store_matrix %1, %arg0[%c0, %c1] <{layout = #xegpu.layout<lane_layout = [4, 4], lane_data = [2, 1]>}> : vector<8x4xf32>, !xegpu.mem_desc<32x32xf32>, index, index
  gpu.return
}
}

// -----
// load_matrix and store_matrix with subgroup_block_io (no coordinate computation)
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @load_store_matrix_3
// CHECK: %[[MAT:.*]] = xegpu.load_matrix %arg0[%{{.*}}, %{{.*}}] <{subgroup_block_io}> :
// CHECK-SAME: !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<block = [16, 1], stride = [1, 32]>>, index, index -> vector<1x2xf32>
// CHECK: xegpu.store_matrix %[[MAT]], %arg0[%{{.*}}, %{{.*}}] <{subgroup_block_io}> :
// CHECK-SAME: vector<1x2xf32>, !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<block = [16, 1], stride = [1, 32]>>, index, index
gpu.func @load_store_matrix_3(%arg0: !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [1, 32], block = [16, 1]>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %1 = xegpu.load_matrix %arg0[%c0, %c1] <{subgroup_block_io, layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>}> :
    !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [1, 32], block = [16, 1]>>, index, index -> vector<16x2xf32>
  xegpu.store_matrix %1, %arg0[%c0, %c1] <{subgroup_block_io, layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>}> :
    vector<16x2xf32>, !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [1, 32], block = [16, 1]>>, index, index
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @elementwise_wrap_around_dim
// CHECK: %[[SRC:.*]] = "test.some_op"()
// CHECK: %[[NEG:.*]] = arith.negf %[[SRC]] : vector<16x1xf16>
// CHECK: gpu.return
gpu.func @elementwise_wrap_around_dim() {
  %0 = "test.some_op"()
    : () -> vector<16x1xf16>
  %1 = arith.negf %0
    : vector<16x1xf16>
   %cl1 = xegpu.convert_layout %1
     <{
       target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
     }> : vector<16x1xf16>
   gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_step_slice
// CHECK:         %[[LANE_ID:.*]] = gpu.lane_id
// CHECK-DAG:     %[[C16:.*]] = arith.constant 16 : index
// CHECK:         %[[REM:.*]] = arith.remui %[[LANE_ID]], %[[C16]] : index
// CHECK:         %[[REM2:.*]] = arith.remui %[[REM]], %[[C16]]{{.*}} : index
// CHECK:         %[[VEC:.*]] = vector.from_elements %[[REM2]] : vector<1xindex>
gpu.func @vector_step_slice() {
  %0 = vector.step : vector<16xindex>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>, dims = [0, 1, 2]>
    }> : vector<16xindex>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_step_slice_unit
// CHECK:         %[[VEC:.*]] = vector.from_elements %{{.*}} : vector<1xindex>
gpu.func @vector_step_slice_unit() {
  %0 = vector.step : vector<1xindex>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>, dims = [0, 1, 3]>
    }> : vector<1xindex>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_step_slice_multi_dist
// CHECK:         %[[LANE_ID:.*]] = gpu.lane_id
// CHECK:         %[[MULI:.*]] = arith.muli %{{.*}}, %{{.*}} : index
// CHECK:         %[[V0:.*]] = arith.remui %[[MULI]], %{{.*}} : index
// CHECK:         %[[SUM1:.*]] = arith.addi %[[MULI]], %{{.*}} : index
// CHECK:         %[[V2:.*]] = arith.remui %[[SUM1]], %{{.*}} : index
// CHECK:         %[[V1:.*]] = arith.addi %[[V0]], %{{.*}} : index
// CHECK:         %[[V3:.*]] = arith.addi %[[V2]], %{{.*}} : index
// CHECK:         %[[VEC:.*]] = vector.from_elements %[[V0]], %[[V1]], %[[V2]], %[[V3]] : vector<4xindex>
gpu.func @vector_step_slice_multi_dist() {
  %0 = vector.step : vector<16xindex>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [2, 4, 2], lane_data = [1, 2, 1]>, dims = [0, 2]>
    }> : vector<16xindex>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_shapecast_rank_increasing
// CHECK:         %[[SC:.*]] = vector.shape_cast %{{.*}} : vector<1xf32> to vector<1x1xf32>
gpu.func @vector_shapecast_rank_increasing() {
  %cst = "test.some_op"()
    : () -> (vector<16xf32>)
  %cast = vector.shape_cast %cst
    : vector<16xf32> to vector<1x16xf32>
  %cast_cl = xegpu.convert_layout %cast
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<1x16xf32>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_shapecast_rank_reducing
// CHECK:         %[[SC:.*]] = vector.shape_cast %{{.*}} : vector<1x1xf32> to vector<1xf32>
gpu.func @vector_shapecast_rank_reducing() {
  %cst = "test.some_op"()
    : () -> (vector<1x16xf32>)
  %cast = vector.shape_cast %cst
    : vector<1x16xf32> to vector<16xf32>
  %cast_cl = xegpu.convert_layout %cast
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>
    }> : vector<16xf32>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_shapecast_rank_increasing_without_slicing_layout
// CHECK:         %[[SC:.*]] = vector.shape_cast %{{.*}} : vector<1xf32> to vector<1x1xf32>
gpu.func @vector_shapecast_rank_increasing_without_slicing_layout() {
  %cst = "test.some_op"()
    : () -> (vector<16xf32>)
  %cast = vector.shape_cast %cst
    : vector<16xf32> to vector<1x16xf32>
  %cast_cl = xegpu.convert_layout %cast
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<1x16xf32>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_broadcast_1d_to_2d
// CHECK: %[[SRC:.*]] = "test.some_op"()
// CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<16xf16> to vector<1xf16>
// CHECK: %[[BCAST:.*]] = vector.broadcast %[[CAST]] : vector<1xf16> to vector<16x1xf16>
gpu.func @vector_broadcast_1d_to_2d(%laneid: index) {
  %0 = "test.some_op"() : () -> vector<16xf16>
  %1 = vector.broadcast %0 : vector<16xf16> to vector<16x16xf16>
  %anchor = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<16x16xf16>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @constant_wrap_around_dim
// CHECK: %[[CST:.*]] = arith.constant dense<1.000000e+00> : vector<16x1xf16>
// CHECK: gpu.return
gpu.func @constant_wrap_around_dim() {
  %0 = arith.constant dense<1.0> : vector<16x1xf16>
  %cl0 = xegpu.convert_layout %0
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<16x1xf16>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_broadcast_2d_to_3d
// CHECK: %[[SRC:.*]] = "test.some_op"()
// CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<16x16xf16> to vector<16x1xf16>
// CHECK: %[[BCAST:.*]] = vector.broadcast %[[CAST]] : vector<16x1xf16> to vector<1x16x1xf16>
gpu.func @vector_broadcast_2d_to_3d(%laneid: index) {
  %0 = "test.some_op"() : () -> vector<16x16xf16>
  %1 = vector.broadcast %0 : vector<16x16xf16> to vector<1x16x16xf16>
  %2 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>
    }> : vector<1x16x16xf16>
  "test.some_use"(%2) : (vector<1x16x16xf16>) -> ()
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_broadcast_2d_to_2d_noop
// CHECK: %[[SRC:.*]] = "test.some_op"()
// CHECK-NOT: vector.broadcast
gpu.func @vector_broadcast_2d_to_2d_noop(%laneid: index) {
  %0 = "test.some_op"() : () -> vector<16x1xf16>
  %1 = vector.broadcast %0 : vector<16x1xf16> to vector<16x16xf16>
  %2 = xegpu.convert_layout %1 <{target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x16xf16>
  "test.some_use"(%2) : (vector<16x16xf16>) -> ()
  gpu.return
}
}

// -----
// Scalar to vector broadcast (with layout)
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_broadcast_scalar_to_vector
// CHECK: %[[SRC:.*]] = "test.some_op"()
// CHECK: %[[BCAST:.*]] = vector.broadcast %[[SRC]] : f16 to vector<16x1xf16>
gpu.func @vector_broadcast_scalar_to_vector(%laneid: index) {
  %0 = "test.some_op"() : () -> f16
  %1 = vector.broadcast %0 : f16 to vector<16x16xf16>
  %2 = xegpu.convert_layout %1 <{target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x16xf16>
  "test.some_use"(%2) : (vector<16x16xf16>) -> ()
  gpu.return
}
}

// -----
// Scalar to vector broadcast (no layout - uniform, should remain unchanged)
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_broadcast_scalar_to_vector_uniform
// CHECK: %[[SRC:.*]] = "test.some_op"()
// CHECK: %[[BCAST:.*]] = vector.broadcast %[[SRC]] : f16 to vector<16x16xf16>
// CHECK: "test.some_use"(%[[BCAST]])
gpu.func @vector_broadcast_scalar_to_vector_uniform(%laneid: index) {
  %0 = "test.some_op"() : () -> f16
  %1 = vector.broadcast %0 : f16 to vector<16x16xf16>
  "test.some_use"(%1) : (vector<16x16xf16>) -> ()
  gpu.return
}
}

// -----
// Each of the 16 lanes holds 2 of the 32 elements, so the shuffles run across
// 16 lanes (XOR 1 to 8), not across the dim's extent of 32.
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_multi_reduction_1d_to_scalar
// CHECK:     %[[SRC:.*]] = "test.some_op"() {{.*}} : () -> vector<32xf32>
// CHECK:     %[[DIST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<32xf32> to vector<2xf32>
// CHECK:     %[[ACC:.*]] = arith.constant 0.000000e+00 : f32
// CHECK:     %[[LANE_RED:.*]] = vector.reduction <add>, %[[DIST]] : vector<2xf32> into f32
// CHECK:     %[[SHFL1:.*]], %{{.*}} = gpu.shuffle xor %[[LANE_RED]], %[[C1:.*]], %[[WIDTH:.*]] : f32
// CHECK:     %[[ADD1:.*]] = arith.addf %[[LANE_RED]], %[[SHFL1]] : f32
// CHECK:     %[[SHFL2:.*]], %{{.*}} = gpu.shuffle xor %[[ADD1]], %[[C2:.*]], %[[WIDTH:.*]] : f32
// CHECK:     %[[ADD2:.*]] = arith.addf %[[ADD1]], %[[SHFL2]] : f32
// CHECK:     %[[SHFL3:.*]], %{{.*}} = gpu.shuffle xor %[[ADD2]], %[[C4:.*]], %[[WIDTH:.*]] : f32
// CHECK:     %[[ADD3:.*]] = arith.addf %[[ADD2]], %[[SHFL3]] : f32
// CHECK:     %[[SHFL4:.*]], %{{.*}} = gpu.shuffle xor %[[ADD3]], %[[C8:.*]], %[[WIDTH:.*]] : f32
// CHECK:     %[[ADD4:.*]] = arith.addf %[[ADD3]], %[[SHFL4]] : f32
// CHECK-NOT: gpu.shuffle
// CHECK:     %[[FINAL:.*]] = arith.addf %[[ADD4]], %[[ACC]] : f32
gpu.func @vector_multi_reduction_1d_to_scalar() {
    %src = "test.some_op"()
      : () -> vector<32xf32>
    %acc = arith.constant 0.0 : f32
    %1 = vector.multi_reduction <add>, %src, %acc
      [0] : vector<32xf32> to f32
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16], lane_data = [1]>, dims = [0]>
    }> : f32
  gpu.return
}

}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_interleave
// CHECK: %[[LHS:.*]] = arith.constant dense<2.000000e+00> : vector<1x1xf32>
// CHECK: %[[RHS:.*]] = arith.constant dense<3.000000e+00> : vector<1x1xf32>
// CHECK: %[[INTERLEAVED:.*]] = vector.interleave %[[LHS]], %[[RHS]] : vector<1x1xf32> -> vector<1x2xf32>
gpu.func @vector_interleave() {
  %0 = arith.constant dense<2.> : vector<8x2xf32>
  %1 = arith.constant dense<3.> : vector<8x2xf32>
  %2 = vector.interleave %0, %1 : vector<8x2xf32> -> vector<8x4xf32>

  %cl1 = xegpu.convert_layout %2
  <{
    target_layout = #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 2]>
  }> : vector<8x4xf32>

  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_deinterleave
// CHECK: %[[SRC:.*]] = arith.constant dense<3.000000e+00> : vector<1x2xf32>
// CHECK: %[[DEINTERLEAVED:.*]] = vector.deinterleave %[[SRC]] : vector<1x2xf32> -> vector<1x1xf32>
gpu.func @vector_deinterleave() {
  %src = arith.constant dense<3.> : vector<8x4xf32>
  %even, %odd = vector.deinterleave %src : vector<8x4xf32> -> vector<8x2xf32>

  %cl1 = xegpu.convert_layout %even
  <{
    target_layout = #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 1]>
  }> : vector<8x2xf32>

  gpu.return
}
}

// -----
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @xegpu_dpas_mx
// CHECK-DAG: %[[CST:.*]] = arith.constant dense<3.000000e+00> : vector<8x1xf8E4M3FN>
// CHECK-DAG: %[[CST_0:.*]] = arith.constant dense<3.000000e+00> : vector<16x1xf8E4M3FN>
// CHECK-DAG: %[[CST_1:.*]] = arith.constant dense<1.000000e+00> : vector<1x2xf8E8M0FNU>
// CHECK-DAG: %[[CST_2:.*]] = arith.constant dense<5.000000e-01> : vector<2x1xf8E8M0FNU>
// CHECK-DAG: %[[SCALE_B:.*]] = vector.shape_cast %[[CST_2]] : vector<2x1xf8E8M0FNU> to vector<2xf8E8M0FNU>
// CHECK-DAG: %[[SCALE_A:.*]] = vector.shape_cast %[[CST_1]] : vector<1x2xf8E8M0FNU> to vector<2xf8E8M0FNU>
// CHECK-DAG: %[[B:.*]] = vector.shape_cast %[[CST_0]] : vector<16x1xf8E4M3FN> to vector<16xf8E4M3FN>
// CHECK-DAG: %[[A:.*]] = vector.shape_cast %[[CST]] : vector<8x1xf8E4M3FN> to vector<8xf8E4M3FN>
// CHECK: %[[RESULT:.*]] = xegpu.dpas_mx %[[A]], %[[B]] scale_a = %[[SCALE_A]] scale_b = %[[SCALE_B]] : (vector<8xf8E4M3FN>, vector<16xf8E4M3FN>, vector<2xf8E8M0FNU>, vector<2xf8E8M0FNU>) -> vector<8xf32>
gpu.func @xegpu_dpas_mx(%arg0: !xegpu.mem_desc<8x8xf16>, %arg1: !xegpu.mem_desc<8x8xf16>) {
  %A = arith.constant dense<3.> : vector<8x16xf8E4M3FN>
  %B = arith.constant dense<3.> : vector<16x16xf8E4M3FN>
  %scale_A = arith.constant dense<1.> : vector<8x2xf8E8M0FNU>
  %scale_B = arith.constant dense<0.5> : vector<2x16xf8E8M0FNU>

  %4 = xegpu.dpas_mx %A, %B scale_a = %scale_A scale_b = %scale_B
  <{layout_a = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_b = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_cd = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_a_scale = #xegpu.layout<lane_layout = [8, 1], lane_data = [1, 1]>,
    layout_b_scale = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
  : (vector<8x16xf8E4M3FN>, vector<16x16xf8E4M3FN>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>)  -> vector<8x16xf32>

  %anchor = xegpu.convert_layout %4
    <{
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
    }> : vector<8x16xf32>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// Partial subgroup lane distribution of a dpas_mx scale operand: a value with
// lane_layout [16, 1] is converted to [8, 1] (half of the 16-lane subgroup) via
// xegpu.convert_layout, then sliced by vector.extract_strided_slice into two
// xegpu.dpas_mx scale_a operands.
//
// Lanes l and l + 8 own the same target coordinates, so both gather from
// l and l + 8 using indexed shuffles across the full 16-lane subgroup.
// Each lane fragment is a single run, so the two fragments are concatenated
// (vector<1x4> -> vector<2x4>).
//
// The slices run against the distributed source: the subgroup-space outer
// offsets [0] and [8] become lane-distributed offsets [0] and [1], reflecting
// the effective subgroup size of 8 (instead of 16) along the distributed dim.
//
// CHECK-LABEL: gpu.func @convert_layout_partial_subgroup
// CHECK: %[[SRC:.*]] = arith.constant dense<1.000000e+00> : vector<1x4xf8E8M0FNU>
// CHECK: %[[LANE:.*]] = gpu.lane_id
// CHECK: %[[LANE_I32:.*]] = arith.index_cast %[[LANE]] : index to i32
// CHECK: %[[OFFSET:.*]] = arith.constant 8 : i32
// CHECK: %[[LOW_LANE:.*]] = arith.remui %[[LANE_I32]], %[[OFFSET]] : i32
// CHECK: %[[HIGH_LANE:.*]] = arith.addi %[[LOW_LANE]], %[[OFFSET]] : i32
// CHECK: %[[WIDTH:.*]] = arith.constant 16 : i32
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : vector<1xi32>
// CHECK: %[[FLAT:.*]] = vector.shape_cast %[[SRC]] : vector<1x4xf8E8M0FNU> to vector<4xf8E8M0FNU>
// CHECK: %[[BUNDLE:.*]] = vector.bitcast %[[FLAT]] : vector<4xf8E8M0FNU> to vector<1xi32>
// CHECK: %[[ELEM:.*]] = vector.extract %[[BUNDLE]][0] : i32 from vector<1xi32>
// CHECK: %[[LOW_WORD:.*]], %{{.*}} = gpu.shuffle idx %[[ELEM]], %[[LOW_LANE]], %[[WIDTH]] : i32
// CHECK: %[[HIGH_WORD:.*]], %{{.*}} = gpu.shuffle idx %[[ELEM]], %[[HIGH_LANE]], %[[WIDTH]] : i32
// CHECK: %[[LOW_INS:.*]] = vector.insert %[[LOW_WORD]], %[[ZERO]] [0] : i32 into vector<1xi32>
// CHECK: %[[HIGH_INS:.*]] = vector.insert %[[HIGH_WORD]], %[[ZERO]] [0] : i32 into vector<1xi32>
// CHECK: %[[LOW_FLAT:.*]] = vector.bitcast %[[LOW_INS]] : vector<1xi32> to vector<4xf8E8M0FNU>
// CHECK: %[[LOW:.*]] = vector.shape_cast %[[LOW_FLAT]] : vector<4xf8E8M0FNU> to vector<1x4xf8E8M0FNU>
// CHECK: %[[HIGH_FLAT:.*]] = vector.bitcast %[[HIGH_INS]] : vector<1xi32> to vector<4xf8E8M0FNU>
// CHECK: %[[HIGH:.*]] = vector.shape_cast %[[HIGH_FLAT]] : vector<4xf8E8M0FNU> to vector<1x4xf8E8M0FNU>
// CHECK: %[[CVT:.*]] = vector.shuffle %[[LOW]], %[[HIGH]] [0, 1] : vector<1x4xf8E8M0FNU>, vector<1x4xf8E8M0FNU>
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %[[CVT]] offsets = [0, 0], sizes = [1, 2], strides = [1, 1] : vector<2x4xf8E8M0FNU> to vector<1x2xf8E8M0FNU>
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %[[CVT]] offsets = [1, 0], sizes = [1, 2], strides = [1, 1] : vector<2x4xf8E8M0FNU> to vector<1x2xf8E8M0FNU>
// CHECK: %[[A0:.*]] = vector.shape_cast %[[S0]] : vector<1x2xf8E8M0FNU> to vector<2xf8E8M0FNU>
// CHECK: xegpu.dpas_mx %{{.*}}, %{{.*}} scale_a = %[[A0]] scale_b = %{{.*}} : (vector<32xf4E2M1FN>, vector<64xf4E2M1FN>, vector<2xf8E8M0FNU>, vector<2xf8E8M0FNU>) -> vector<8xf32>
// CHECK: %[[A1:.*]] = vector.shape_cast %[[S1]] : vector<1x2xf8E8M0FNU> to vector<2xf8E8M0FNU>
// CHECK: xegpu.dpas_mx %{{.*}}, %{{.*}} scale_a = %[[A1]] scale_b = %{{.*}} : (vector<32xf4E2M1FN>, vector<64xf4E2M1FN>, vector<2xf8E8M0FNU>, vector<2xf8E8M0FNU>) -> vector<8xf32>
gpu.func @convert_layout_partial_subgroup() {
  %a = arith.constant dense<1.0> : vector<8x64xf4E2M1FN>
  %b = arith.constant dense<1.0> : vector<64x16xf4E2M1FN>
  %scale_b = arith.constant dense<1.0> : vector<2x16xf8E8M0FNU>
  %scale_a_src = arith.constant dense<1.0> : vector<16x4xf8E8M0FNU>
  %cvt = xegpu.convert_layout %scale_a_src
    <{
      input_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [8, 1], lane_data = [1, 1]>
    }> : vector<16x4xf8E8M0FNU>
  %scale_a0 = vector.extract_strided_slice %cvt
    offsets = [0, 0], sizes = [8, 2], strides = [1, 1]
    : vector<16x4xf8E8M0FNU> to vector<8x2xf8E8M0FNU>
  %scale_a1 = vector.extract_strided_slice %cvt
    offsets = [8, 0], sizes = [8, 2], strides = [1, 1]
    : vector<16x4xf8E8M0FNU> to vector<8x2xf8E8M0FNU>
  %res0 = xegpu.dpas_mx %a, %b scale_a = %scale_a0 scale_b = %scale_b <{
    layout_a = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_a_scale = #xegpu.layout<lane_layout = [8, 1], lane_data = [1, 1]>,
    layout_b = #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>,
    layout_b_scale = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_cd = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
  }> : (vector<8x64xf4E2M1FN>, vector<64x16xf4E2M1FN>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<8x16xf32>
  %res1 = xegpu.dpas_mx %a, %b scale_a = %scale_a1 scale_b = %scale_b <{
    layout_a = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_a_scale = #xegpu.layout<lane_layout = [8, 1], lane_data = [1, 1]>,
    layout_b = #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>,
    layout_b_scale = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    layout_cd = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
  }> : (vector<8x64xf4E2M1FN>, vector<64x16xf4E2M1FN>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<8x16xf32>
  gpu.return
}
}

// -----
// Two distributed dims: lane_layout [1, 2, 8] splits dims 1 and 2, so each
// carries its own lane count and both the size and the offset along it are
// rescaled by that count. Dim 0 is not split and keeps its offset.
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @extract_strided_slice_two_distributed_dims
// CHECK:         %[[SRC:.*]] = "test.some_op"()
// CHECK:         %[[DIST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<16x32x32xbf16> to vector<16x16x4xbf16>
// CHECK:         vector.extract_strided_slice %[[DIST]] offsets = [3, 2, 2], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<16x16x4xbf16> to vector<1x2x2xbf16>
gpu.func @extract_strided_slice_two_distributed_dims() {
  %src = "test.some_op"() : () -> vector<16x32x32xbf16>
  %0 = vector.extract_strided_slice %src offsets = [3, 4, 16], sizes = [1, 4, 16], strides = [1, 1, 1]
    : vector<16x32x32xbf16> to vector<1x4x16xbf16>
  // Anchors the layout on %0; recoverTemporaryLayouts derives the operand's
  // layout from it.
  %1 = xegpu.convert_layout %0
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 2, 8], lane_data = [1, 1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [1, 2, 8], lane_data = [1, 1, 1]>
    }> : vector<1x4x16xbf16>
  gpu.return
}
}

// -----
// A distributed dim that is also packed: lane_data 4 on dim 1, so a lane owns 4
// contiguous columns. The slice covers the whole dim, so only its size rescales.
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @extract_strided_slice_packed_distributed_dim
// CHECK:         %[[SRC:.*]] = "test.some_op"()
// CHECK:         %[[DIST:.*]] = builtin.unrealized_conversion_cast %[[SRC]] : vector<8x64xbf16> to vector<8x4xbf16>
// CHECK:         vector.extract_strided_slice %[[DIST]] offsets = [0, 0], sizes = [1, 4], strides = [1, 1] : vector<8x4xbf16> to vector<1x4xbf16>
gpu.func @extract_strided_slice_packed_distributed_dim() {
  %src = "test.some_op"() : () -> vector<8x64xbf16>
  %0 = vector.extract_strided_slice %src offsets = [0, 0], sizes = [1, 64], strides = [1, 1]
    : vector<8x64xbf16> to vector<1x64xbf16>
  %1 = xegpu.convert_layout %0
    <{
      input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 4]>,
      target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 4]>
    }> : vector<1x64xbf16>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_reduction_fastmath
// CHECK:       vector.reduction <maximumf>, %{{.*}} fastmath<nnan,nsz> : vector<2xf32> into f32
// CHECK-COUNT-5: arith.maximumf %{{.*}}, %{{.*}} fastmath<nnan,nsz> : f32
gpu.func @vector_reduction_fastmath() {
  %acc = arith.constant 1.0 : f32
  %0 = "test.some_op"() : () -> vector<32xf32>
  %2 = vector.reduction <maximumf>, %0, %acc fastmath<nnan,nsz> : vector<32xf32> into f32
  %anchor = xegpu.convert_layout %2
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16], lane_data = [1]>, dims = [0]>
    }> : f32
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_cross_lane_fastmath
// CHECK:       vector.reduction <maximumf>, %{{.*}} fastmath<nnan,nsz> : vector<1xf32> into f32
// CHECK-COUNT-5: arith.maximumf %{{.*}}, %{{.*}} fastmath<nnan,nsz> : f32
// CHECK:       vector.reduction <maximumf>, %{{.*}} fastmath<nnan,nsz> : vector<1xf32> into f32
// CHECK-COUNT-5: arith.maximumf %{{.*}}, %{{.*}} fastmath<nnan,nsz> : f32
gpu.func @vector_multi_reduction_cross_lane_fastmath(%laneid: index) {
  %src = "test.some_op"() : () -> vector<2x16xf32>
  %acc = arith.constant dense<1.0>  : vector<2xf32>
  %1 = vector.multi_reduction <maximumf>, %src, %acc fastmath<nnan,nsz>
      [1] : vector<2x16xf32> to vector<2xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, dims = [1]>
    }> : vector<2xf32>
  gpu.return
}

// CHECK-LABEL: gpu.func @vector_multi_reduction_lane_local_fastmath
// CHECK:       vector.reduction <maximumf>, %{{.*}}, %{{.*}} fastmath<nnan,nsz> : vector<12xf32> into f32
gpu.func @vector_multi_reduction_lane_local_fastmath(%laneid: index) {
  %src = "test.some_op"() : () -> vector<16x12xf32>
  %acc = arith.constant dense<1.0>  : vector<16xf32>
  %1 = vector.multi_reduction <maximumf>, %src, %acc fastmath<nnan,nsz>
      [1] : vector<16x12xf32> to vector<16xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>, dims = [1]>
    }> : vector<16xf32>
  gpu.return
}
}

// -----
// Only 8 lanes hold the reduction dim, each with 4 elements: the shuffles run
// across those 8 lanes, not across the dim's extent of 32.
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_multi_reduction_lane_data_on_reduction_dim
// CHECK: %[[RED:.*]] = vector.reduction <maximumf>, %{{.*}} : vector<4xf32> into f32
// CHECK: %[[S1:.*]], %{{.*}} = gpu.shuffle xor %[[RED]], %{{.*}}, %{{.*}} : f32
// CHECK: %[[M1:.*]] = arith.maximumf %[[RED]], %[[S1]] : f32
// CHECK: %[[S2:.*]], %{{.*}} = gpu.shuffle xor %[[M1]], %{{.*}}, %{{.*}} : f32
// CHECK: %[[M2:.*]] = arith.maximumf %[[M1]], %[[S2]] : f32
// CHECK: %[[S3:.*]], %{{.*}} = gpu.shuffle xor %[[M2]], %{{.*}}, %{{.*}} : f32
// CHECK: %[[M3:.*]] = arith.maximumf %[[M2]], %[[S3]] : f32
// CHECK-NOT: gpu.shuffle
// CHECK: arith.maximumf %[[M3]], %{{.*}} : f32
gpu.func @vector_multi_reduction_lane_data_on_reduction_dim(%laneid: index) {
  %src = arith.constant dense<0.0> : vector<2x32xf32>
  %acc = arith.constant dense<0.0> : vector<2xf32>
  %1 = vector.multi_reduction <maximumf>, %src, %acc
      [1] : vector<2x32xf32> to vector<2xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [2, 8], lane_data = [1, 4]>, dims = [1]>
    }> : vector<2xf32>
  gpu.return
}
}

// -----
// The reduced dim 0 holds 2 lanes, and dim 1 with 8 lanes varies faster in the
// lane id, so the lanes of dim 0 are 8 apart: a single shuffle with XOR 8 over
// all 16 lanes.
gpu.module @xevm_module {
// CHECK-LABEL: gpu.func @vector_multi_reduction_strided_reduction_lanes
// CHECK: %[[RED:.*]] = vector.reduction <add>, %{{.*}} : vector<16xf32> into f32
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
// CHECK: %[[S:.*]], %{{.*}} = gpu.shuffle xor %[[RED]], %[[C8]], %[[C16]] : f32
// CHECK: %[[SUM:.*]] = arith.addf %[[RED]], %[[S]] : f32
// CHECK-NOT: gpu.shuffle
// CHECK: arith.addf %[[SUM]], %{{.*}} : f32
gpu.func @vector_multi_reduction_strided_reduction_lanes(%laneid: index) {
  %src = arith.constant dense<0.0> : vector<32x8xf32>
  %acc = arith.constant dense<0.0> : vector<8xf32>
  %1 = vector.multi_reduction <add>, %src, %acc [0] : vector<32x8xf32> to vector<8xf32>
  %cl1 = xegpu.convert_layout %1
    <{
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [2, 8], lane_data = [1, 1]>, dims = [0]>
    }> : vector<8xf32>
  gpu.return
}
}

// -----
gpu.module @xevm_module {
// The input uses eight of the 16 lanes per replica. The target slice preserves
// stride 1 and replicates each fragment across four lane groups. With
// lane_data[0] = 2, each source lane holds two runs of two rows. Take a whole
// run from each source lane before advancing to the next run.
// CHECK-LABEL: gpu.func @convert_layout_partial_subgroup_two_runs
// CHECK: %[[WIDTH:.*]] = arith.constant 16 : i32
// CHECK: gpu.shuffle idx %{{.*}}, %{{.*}}, %[[WIDTH]] : i32
// CHECK: gpu.shuffle idx %{{.*}}, %{{.*}}, %[[WIDTH]] : i32
// CHECK: %[[LOW:.*]] = vector.shape_cast %{{.*}} : vector<4xf8E8M0FNU> to vector<4x1xf8E8M0FNU>
// CHECK: %[[HIGH:.*]] = vector.shape_cast %{{.*}} : vector<4xf8E8M0FNU> to vector<4x1xf8E8M0FNU>
// CHECK: vector.shuffle %[[LOW]], %[[HIGH]] [0, 1, 4, 5, 2, 3, 6, 7] : vector<4x1xf8E8M0FNU>, vector<4x1xf8E8M0FNU>
gpu.func @convert_layout_partial_subgroup_two_runs() {
  %src = "test.some_op"() : () -> vector<32x1xf8E8M0FNU>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.layout<lane_layout = [8, 1], lane_data = [2, 1]>,
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [4, 4, 1], lane_data = [2, 1, 1], order = [2, 0, 1]>, dims = [1]>
    }> : vector<32x1xf8E8M0FNU>
  gpu.return
}
}

// -----

gpu.module @xevm_module {
// Pad each 16-bit fragment for the two indexed i32 gathers, then remove
// the padding from both fragments before combining them.
// CHECK-LABEL: gpu.func @convert_layout_partial_subgroup_narrow_fragment
// CHECK: vector.insert_strided_slice {{.*}} : vector<2xf8E8M0FNU> into vector<4xf8E8M0FNU>
// CHECK: vector.bitcast {{.*}} : vector<4xf8E8M0FNU> to vector<1xi32>
// CHECK-COUNT-2: gpu.shuffle idx
// CHECK: vector.extract_strided_slice {{.*}} offsets = [0], sizes = [2], strides = [1]
// CHECK: %[[LOW:.*]] = vector.shape_cast {{.*}} : vector<2xf8E8M0FNU> to vector<1x2xf8E8M0FNU>
// CHECK: vector.extract_strided_slice {{.*}} offsets = [0], sizes = [2], strides = [1]
// CHECK: %[[HIGH:.*]] = vector.shape_cast {{.*}} : vector<2xf8E8M0FNU> to vector<1x2xf8E8M0FNU>
// CHECK: vector.shuffle %[[LOW]], %[[HIGH]] [0, 1]
gpu.func @convert_layout_partial_subgroup_narrow_fragment() {
  %src = "test.some_op"() : () -> vector<16x2xf8E8M0FNU>
  %cvt = xegpu.convert_layout %src <{
    input_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>,
    target_layout = #xegpu.layout<lane_layout = [8, 1], lane_data = [1, 1]>
  }> : vector<16x2xf8E8M0FNU>
  gpu.return
}
}

// -----

gpu.module @xevm_module {
// The inner dimension has two distribution units. Interleave one column
// from the low and high fragments of each unit, giving [lo0, hi0, lo1, hi1].
// CHECK-LABEL: gpu.func @convert_layout_partial_subgroup_inner_dim
// CHECK-COUNT-2: gpu.shuffle idx
// CHECK: %[[LOW:.*]] = vector.shape_cast {{.*}} : vector<4xf8E8M0FNU> to vector<2x2xf8E8M0FNU>
// CHECK: %[[HIGH:.*]] = vector.shape_cast {{.*}} : vector<4xf8E8M0FNU> to vector<2x2xf8E8M0FNU>
// CHECK: %[[LO0:.*]] = vector.extract_strided_slice %[[LOW]] offsets = [0, 0], sizes = [2, 1]
// CHECK: %[[HI0:.*]] = vector.extract_strided_slice %[[HIGH]] offsets = [0, 0], sizes = [2, 1]
// CHECK: %[[R0:.*]] = vector.insert_strided_slice %[[LO0]], %{{.*}} offsets = [0, 0]
// CHECK: %[[R1:.*]] = vector.insert_strided_slice %[[HI0]], %[[R0]] offsets = [0, 1]
// CHECK: %[[LO1:.*]] = vector.extract_strided_slice %[[LOW]] offsets = [0, 1], sizes = [2, 1]
// CHECK: %[[HI1:.*]] = vector.extract_strided_slice %[[HIGH]] offsets = [0, 1], sizes = [2, 1]
// CHECK: %[[R2:.*]] = vector.insert_strided_slice %[[LO1]], %[[R1]] offsets = [0, 2]
// CHECK: vector.insert_strided_slice %[[HI1]], %[[R2]] offsets = [0, 3]
gpu.func @convert_layout_partial_subgroup_inner_dim() {
  %src = "test.some_op"() : () -> vector<2x32xf8E8M0FNU>
  %cvt = xegpu.convert_layout %src <{
    input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
    target_layout = #xegpu.layout<lane_layout = [1, 8], lane_data = [1, 1]>
  }> : vector<2x32xf8E8M0FNU>
  gpu.return
}
}

// -----

gpu.module @xevm_module {
// A fourfold shrink still falls back to SLM when the block size is known.
// CHECK-LABEL: gpu.func @convert_layout_quarter_shrink_via_slm
// CHECK: memref.alloca() : memref<{{[0-9]+}}xi8, 3>
// CHECK: xegpu.store_matrix
// CHECK: xegpu.fence memory_kind = slm
// CHECK: xegpu.load_matrix
gpu.func @convert_layout_quarter_shrink_via_slm()
    kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
  %src = arith.constant dense<1.0> : vector<16x4xf8E8M0FNU>
  %cvt = xegpu.convert_layout %src <{
    input_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>,
    target_layout = #xegpu.layout<lane_layout = [4, 1], lane_data = [1, 1]>
  }> : vector<16x4xf8E8M0FNU>
  gpu.return
}
}
