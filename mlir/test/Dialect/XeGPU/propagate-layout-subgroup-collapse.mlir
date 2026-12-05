// RUN: mlir-opt -xevm-attach-target='chip=bmg' --xegpu-propagate-layout='layout-kind=subgroup' %s | FileCheck %s

// The split shape_cast of the scales gets its layout through a chain of
// transposes and shape_casts of slice layouts from the dpas B operand. Its
// slice layout keeps the sliced dim 3 in place, and collapsing the split dims
// 4 and 5 gives the load a slice layout that tiles 2x1x32x16.
gpu.module @test {
  gpu.func @shape_cast_split_slice_after_transposes(%a: memref<256x128xf16>, %b: memref<128x256xf16>, %s: memref<2x1x32x16xf16>, %c: memref<256x256xf32>) kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
    %a_desc = xegpu.create_nd_tdesc %a : memref<256x128xf16> -> !xegpu.tensor_desc<256x128xf16>
    %a_val = xegpu.load_nd %a_desc[0, 0] : !xegpu.tensor_desc<256x128xf16> -> vector<256x128xf16>
    %b_desc = xegpu.create_nd_tdesc %b : memref<128x256xf16> -> !xegpu.tensor_desc<128x256xf16>
    %b_val = xegpu.load_nd %b_desc[0, 0] : !xegpu.tensor_desc<128x256xf16> -> vector<128x256xf16>
    %s_desc = xegpu.create_nd_tdesc %s : memref<2x1x32x16xf16> -> !xegpu.tensor_desc<2x1x32x16xf16>
    %s_val = xegpu.load_nd %s_desc[0, 0, 0, 0] : !xegpu.tensor_desc<2x1x32x16xf16> -> vector<2x1x32x16xf16>
    // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.slice<#xegpu.layout<sg_layout = [2, 4, 1, 1, 4], sg_data = [1, 1, 32, 1, 4], order = [2, 4, 0, 3, 1]>, dims = [3]>}> : !xegpu.tensor_desc<2x1x32x16xf16
    // CHECK: vector.shape_cast {{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [2, 4, 1, 1, 4, 1], sg_data = [1, 1, 32, 1, 1, 4], order = [2, 4, 0, 3, 5, 1]>, dims = [3]>} : vector<2x1x32x16xf16> to vector<2x1x32x4x4xf16>
    %0 = vector.shape_cast %s_val : vector<2x1x32x16xf16> to vector<2x1x32x4x4xf16>
    %1 = vector.transpose %0, [0, 3, 2, 1, 4] : vector<2x1x32x4x4xf16> to vector<2x4x32x1x4xf16>
    %2 = vector.shape_cast %1 : vector<2x4x32x1x4xf16> to vector<256x4xf16>
    %3 = vector.transpose %2, [1, 0] : vector<256x4xf16> to vector<4x256xf16>
    %4 = vector.shape_cast %3 : vector<4x256xf16> to vector<4x1x256xf16>
    %5 = vector.broadcast %4 : vector<4x1x256xf16> to vector<4x32x256xf16>
    %6 = vector.shape_cast %5 : vector<4x32x256xf16> to vector<128x256xf16>
    %7 = arith.mulf %b_val, %6 : vector<128x256xf16>
    %acc = arith.constant dense<0.0> : vector<256x256xf32>
    %8 = xegpu.dpas %a_val, %7, %acc : vector<256x128xf16>, vector<128x256xf16>, vector<256x256xf32> -> vector<256x256xf32>
    %c_desc = xegpu.create_nd_tdesc %c : memref<256x256xf32> -> !xegpu.tensor_desc<256x256xf32>
    xegpu.store_nd %8, %c_desc[0, 0] : vector<256x256xf32>, !xegpu.tensor_desc<256x256xf32>
    gpu.return
  }
}
