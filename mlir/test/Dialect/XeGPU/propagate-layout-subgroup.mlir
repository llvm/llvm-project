// RUN: mlir-opt -xevm-attach-target='chip=cri' -test-xegpu-propagate-layouts="layout-kind=subgroup" -split-input-file %s | FileCheck %s

gpu.module @test {
  // CHECK-LABEL: gpu.func @transpose_sliced_unit_axes
  // CHECK: xegpu.load_nd
  // CHECK-SAME: layout = #xegpu.slice<#xegpu.layout<sg_layout = [1, 1, 4, 1], sg_data = [64, 1, 1, 64], order = [3, 1, 0, 2]>, dims = [0]>
  // CHECK: vector.transpose
  // CHECK-SAME: layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 1, 1, 4], sg_data = [64, 1, 64, 1], order = [2, 1, 0, 3]>, dims = [0]>
  gpu.func @transpose_sliced_unit_axes(%metadata: memref<1x1x64xf16>, %output: memref<64x64xf16>) kernel attributes {intel_reqd_sub_group_size = 16 : i32, known_block_size = array<i32: 64, 1, 1>} {
    %desc = xegpu.create_nd_tdesc %metadata : memref<1x1x64xf16> -> !xegpu.tensor_desc<1x1x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %loaded = xegpu.load_nd %desc[0, 0, 0] : !xegpu.tensor_desc<1x1x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<1x1x64xf16>
    %transposed = vector.transpose %loaded, [0, 2, 1] : vector<1x1x64xf16> to vector<1x64x1xf16>
    %broadcast = vector.broadcast %transposed : vector<1x64x1xf16> to vector<64x1x64x1xf16>
    %permuted = vector.transpose %broadcast, [1, 2, 3, 0] : vector<64x1x64x1xf16> to vector<1x64x1x64xf16>
    %tile = vector.shape_cast %permuted : vector<1x64x1x64xf16> to vector<64x64xf16>
    %out_desc = xegpu.create_nd_tdesc %output : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    xegpu.store_nd %tile, %out_desc[0, 0] <{layout = #xegpu.layout<sg_layout = [1, 4], sg_data = [64, 64], order = [0, 1]>}> : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}

// -----

// The transpose source layout is the consumer's slice layout with its parent
// transposed. The sliced dim 2 stays in place; parent dims 0 and 1 swap.
gpu.module @test {
  // CHECK-LABEL: gpu.func @transpose_slice_trailing_dim
  // CHECK: arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 2, 2], sg_data = [8, 16, 32], order = [2, 0, 1]>, dims = [2]>}
  gpu.func @transpose_slice_trailing_dim() kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %src = arith.constant dense<1.0> : vector<32x32xf32>
    %t = vector.transpose %src, [1, 0] : vector<32x32xf32> to vector<32x32xf32>
    %c = xegpu.convert_layout %t <{target_layout = #xegpu.slice<#xegpu.layout<sg_layout = [2, 4, 2], sg_data = [16, 8, 32]>, dims = [2]>}> : vector<32x32xf32>
    "test.use"(%c) : (vector<32x32xf32>) -> ()
    gpu.return
  }
}

// -----

// Non-consecutive sliced dims 0 and 2 stay in place; parent dims 1 and 3 swap.
gpu.module @test {
  // CHECK-LABEL: gpu.func @transpose_slice_non_consecutive_dims
  // CHECK: arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [2, 4, 1, 2], sg_data = [8, 8, 4, 16], order = [1, 2, 3, 0]>, dims = [0, 2]>}
  gpu.func @transpose_slice_non_consecutive_dims() kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %src = arith.constant dense<1.0> : vector<32x32xf32>
    %t = vector.transpose %src, [1, 0] : vector<32x32xf32> to vector<32x32xf32>
    %c = xegpu.convert_layout %t <{target_layout = #xegpu.slice<#xegpu.layout<sg_layout = [2, 2, 1, 4], sg_data = [8, 16, 4, 8]>, dims = [0, 2]>}> : vector<32x32xf32>
    "test.use"(%c) : (vector<32x32xf32>) -> ()
    gpu.return
  }
}

// -----

// The split shape_cast of the scales gets a slice layout from the dpas B
// operand through transposes and shape_casts. The sliced parent dim 3 stays in
// place, and collapsing the split parent dims 4 and 5 gives the load a slice
// layout that tiles 2x1x32x16.
gpu.module @test {
  // CHECK-LABEL: gpu.func @shape_cast_split_slice_after_transposes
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

// -----

gpu.module @test {
  // CHECK-LABEL: func.func @store_nd
  // CHECK-SAME: %[[ARG_0:.*]]: memref<256x128xf32>
  func.func @store_nd(%src: memref<256x128xf32>) {
    // CHECK: %[[TDESC:.*]] = xegpu.create_nd_tdesc %[[ARG_0]] : memref<256x128xf32>
    // CHECK-SAME: -> !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>>
    // CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TDESC]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
    // CHECK-SAME: : !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>>
    // CHECK-SAME: -> vector<256x128xf32>
    // CHECK: xegpu.store_nd %[[LOAD]], %[[TDESC]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
    // CHECK-SAME: : vector<256x128xf32>, !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>>
    %tdesc = xegpu.create_nd_tdesc %src : memref<256x128xf32> -> !xegpu.tensor_desc<256x128xf32>
    %load = xegpu.load_nd %tdesc[0, 0] : !xegpu.tensor_desc<256x128xf32> -> vector<256x128xf32>
    xegpu.store_nd %load, %tdesc[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
      : vector<256x128xf32>, !xegpu.tensor_desc<256x128xf32>
    return
  }
}

// -----

gpu.module @test {
  // CHECK-LABEL: vector_transpose
  // CHECK-SAME: %[[ARG_0:.*]]: memref<256x128xf32>
  // CHECK-SAME: %[[ARG_1:.*]]: memref<128x256xf32>
  func.func @vector_transpose(%src: memref<256x128xf32>, %src1: memref<128x256xf32>) {
    // CHECK: %[[TDESC_LD:.*]] = xegpu.create_nd_tdesc %[[ARG_0]] : memref<256x128xf32> ->
    // CHECK-SAME: !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 16], order = [0, 1]>>
    // CHECK: %[[TDESC_ST:.*]] = xegpu.create_nd_tdesc %[[ARG_1]] : memref<128x256xf32> ->
    // CHECK-SAME: !xegpu.tensor_desc<128x256xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 64], order = [1, 0]>>

    // CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TDESC_LD]][0, 0] <{layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 16], order = [0, 1]>}>
    // CHECK-SAME: !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 16], order = [0, 1]>> -> vector<256x128xf32>

    // CHECK: %[[TRANSPOSED:.*]] = vector.transpose %2, [1, 0]
    // CHECK-SAME {layout_result_0 = #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 64], order = [1, 0]>} : vector<256x128xf32> to vector<128x256xf32>

    // CHECK: xegpu.store_nd %[[TRANSPOSED]], %[[TDESC_ST]][0, 0]
    // CHECK-SAME: <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 64], order = [1, 0]>}> : vector<128x256xf32>,
    // CHECK-SAME: !xegpu.tensor_desc<128x256xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 64], order = [1, 0]>>
    %tdesc = xegpu.create_nd_tdesc %src : memref<256x128xf32> -> !xegpu.tensor_desc<256x128xf32>
    %tdesc1 = xegpu.create_nd_tdesc %src1 : memref<128x256xf32> -> !xegpu.tensor_desc<128x256xf32>
    %load = xegpu.load_nd %tdesc[0, 0] : !xegpu.tensor_desc<256x128xf32> -> vector<256x128xf32>
    %trans = vector.transpose %load, [1, 0] : vector<256x128xf32> to vector<128x256xf32>
    xegpu.store_nd %trans, %tdesc1[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 64], order = [1, 0]>}>
        : vector<128x256xf32>, !xegpu.tensor_desc<128x256xf32>
    return
  }
}

// -----
gpu.module @test {
  // CHECK-LABEL: vector_transpose
  // CHECK-SAME: %[[ARG_0:.*]]: memref<256x128xf32>
  // CHECK-SAME: %[[ARG_1:.*]]: memref<128x256xf32>
  gpu.func @vector_transpose(%src: memref<256x128xf32>, %src1: memref<128x256xf32>) kernel attributes
      {known_block_size = array<i32: 1, 32, 16>} {
    // CHECK: %[[TDESC_LD:.*]] = xegpu.create_nd_tdesc %[[ARG_0]] : memref<256x128xf32> ->
    // CHECK-SAME: !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], order = [0, 1]>>
    // CHECK: %[[TDESC_ST:.*]] = xegpu.create_nd_tdesc %[[ARG_1]] : memref<128x256xf32> ->
    // CHECK-SAME: !xegpu.tensor_desc<128x256xf32, #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 32]>>

    // CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TDESC_LD]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], order = [0, 1]>}> :
    // CHECK-SAME: !xegpu.tensor_desc<256x128xf32, #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], order = [0, 1]>> -> vector<256x128xf32>

    // CHECK: %[[TRANSPOSED:.*]] = vector.transpose %2, [1, 0]
    // CHECK-SAME {layout_result_0 = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 32]>} : vector<256x128xf32> to vector<128x256xf32>

    // CHECK: xegpu.store_nd %[[TRANSPOSED]], %[[TDESC_ST]][0, 0]
    // CHECK-SAME: <{layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 32]>}> : vector<128x256xf32>,
    // CHECK-SAME: !xegpu.tensor_desc<128x256xf32, #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 32]>>
    %tdesc = xegpu.create_nd_tdesc %src : memref<256x128xf32> -> !xegpu.tensor_desc<256x128xf32>
    %tdesc1 = xegpu.create_nd_tdesc %src1 : memref<128x256xf32> -> !xegpu.tensor_desc<128x256xf32>
    %load = xegpu.load_nd %tdesc[0, 0] : !xegpu.tensor_desc<256x128xf32> -> vector<256x128xf32>
    %trans = vector.transpose %load, [1, 0] : vector<256x128xf32> to vector<128x256xf32>
    xegpu.store_nd %trans, %tdesc1[0, 0] : vector<128x256xf32>, !xegpu.tensor_desc<128x256xf32>
    gpu.return
  }
}

// -----
gpu.module @test {
  // CHECK-LABEL: dpas
  // CHECK-SAME: %[[A_MEMREF:.*]]: memref<128x128xf16>, %[[B_MEMREF:.*]]: memref<128x128xf16>
  // CHECK-SAME: %[[CD_MEMREF:.*]]: memref<128x128xf32>
  gpu.func @dpas(%a: memref<128x128xf16>, %b: memref<128x128xf16>, %d: memref<128x128xf32>) kernel attributes
      {known_block_size = array<i32: 1, 64, 16>} {
  // CHECK: %[[TDESC_A:.*]] = xegpu.create_nd_tdesc %[[A_MEMREF]] : memref<128x128xf16> ->
  // CHECK-SAME: !xegpu.tensor_desc<128x128xf16, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 128]>>

  // CHECK: %[[A_LOADED:.*]] = xegpu.load_nd %[[TDESC_A]][0, 0]
  // CHECK-SAME: <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 128]>}>
  // CHECK-SAME: : !xegpu.tensor_desc<128x128xf16, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 128]>> -> vector<128x128xf16>

  // CHECK: %[[TDESC_B:.*]] = xegpu.create_nd_tdesc %[[B_MEMREF]] : memref<128x128xf16> ->
  // CHECK-SAME: !xegpu.tensor_desc<128x128xf16, #xegpu.layout<sg_layout = [8, 8], sg_data = [128, 16]>>

  // CHECK: %[[B_LOADED:.*]] = xegpu.load_nd %[[TDESC_B]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [128, 16]>}>
  // CHECK-SAME: : !xegpu.tensor_desc<128x128xf16, #xegpu.layout<sg_layout = [8, 8], sg_data = [128, 16]>> -> vector<128x128xf16>

  // CHECK: %[[DPAS_RES:.*]] = xegpu.dpas %[[A_LOADED]], %[[B_LOADED]]
  // CHECK-SAME: <{layout_a = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 128]>,
  // CHECK-SAME: layout_b = #xegpu.layout<sg_layout = [8, 8], sg_data = [128, 16]>,
  // CHECK-SAME: layout_cd = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> :
  // CHECK-SAME: vector<128x128xf16>, vector<128x128xf16> -> vector<128x128xf32>

  // CHECK: %[[TDESC_ST:.*]] = xegpu.create_nd_tdesc %[[CD_MEMREF]] : memref<128x128xf32> ->
  // CHECK-SAME: !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>

  // CHECK: xegpu.store_nd %[[DPAS_RES]], %[[TDESC_ST]][0, 0]
  // CHECK-SAME: <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> :
  // CHECK-SAME: vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>

    %tdesc_a = xegpu.create_nd_tdesc %a : memref<128x128xf16> -> !xegpu.tensor_desc<128x128xf16>
    %load_a =  xegpu.load_nd %tdesc_a[0, 0] : !xegpu.tensor_desc<128x128xf16> -> vector<128x128xf16>
    %tdesc_b = xegpu.create_nd_tdesc %b : memref<128x128xf16> -> !xegpu.tensor_desc<128x128xf16>
    %load_b =  xegpu.load_nd %tdesc_b[0, 0] : !xegpu.tensor_desc<128x128xf16> -> vector<128x128xf16>
    %dpas = xegpu.dpas %load_a, %load_b : vector<128x128xf16>, vector<128x128xf16> -> vector<128x128xf32>
    %tdesc_cd = xegpu.create_nd_tdesc %d : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32>
    xegpu.store_nd %dpas, %tdesc_cd[0, 0] : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32>
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: vector_row_reduction
// CHECK: %[[REDUCE:.*]] = vector.multi_reduction <add>, %{{.*}}, %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [32, 1], sg_data = [1, 64]>, dims = [1]>}
  gpu.func @vector_row_reduction(%src: memref<32x64xf32>, %dst: memref<32xf32>) kernel attributes {known_block_size = array<i32: 1, 32, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<32xf32>
    %tdesc_src = xegpu.create_nd_tdesc %src : memref<32x64xf32> -> !xegpu.tensor_desc<32x64xf32>
    %load = xegpu.load_nd %tdesc_src[0, 0] : !xegpu.tensor_desc<32x64xf32> -> vector<32x64xf32>
    %reduce = vector.multi_reduction <add>, %load, %cst [1] : vector<32x64xf32> to vector<32xf32>
    %tdesc_dst = xegpu.create_nd_tdesc %dst : memref<32xf32> -> !xegpu.tensor_desc<32xf32>
    xegpu.store_nd %reduce, %tdesc_dst[0] <{layout = #xegpu.layout<sg_layout = [32], sg_data = [1]>}>
      : vector<32xf32>, !xegpu.tensor_desc<32xf32>
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: vector_row_reduction_scalar
// CHECK: %[[REDUCE:.*]] = vector.multi_reduction <add>, %{{.*}}, %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [32, 1], sg_data = [1, 64]>, dims = [0, 1]>}
  gpu.func @vector_row_reduction_scalar(%src: memref<32x64xf32>, %dst: memref<32xf32>) kernel attributes {known_block_size = array<i32: 1, 32, 16>} {
    %cst = arith.constant 0.000000e+00 : f32
    %tdesc_src = xegpu.create_nd_tdesc %src : memref<32x64xf32> -> !xegpu.tensor_desc<32x64xf32>
    %load = xegpu.load_nd %tdesc_src[0, 0] : !xegpu.tensor_desc<32x64xf32> -> vector<32x64xf32>
    %reduce = vector.multi_reduction <add>, %load, %cst [0, 1] : vector<32x64xf32> to f32
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: vector_nest_reduction
  gpu.func @vector_nest_reduction(%src: memref<32x128xf32>, %dst: memref<32xf32>) kernel attributes {known_block_size = array<i32: 1, 32, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<32xf32>
    %cst1 = arith.constant dense<0.000000e+00> : vector<32x128xf32>
    %tdesc_src = xegpu.create_nd_tdesc %src : memref<32x128xf32> -> !xegpu.tensor_desc<32x128xf32>
    %load = xegpu.load_nd %tdesc_src[0, 0] : !xegpu.tensor_desc<32x128xf32> -> vector<32x128xf32>
    %bcast1 = vector.broadcast %load: vector<32x128xf32> to vector<4x32x128xf32>

  // CHECK: %[[BCAST1:.*]] = vector.broadcast %{{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>} : vector<32x128xf32> to vector<4x32x128xf32>
  // CHECK: %[[BCAST:.*]] = vector.multi_reduction <add>, %[[BCAST1]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>} [0] : vector<4x32x128xf32> to vector<32x128xf32>
  // CHECK: %[[REDUCE:.*]] = vector.multi_reduction <add>, %[[BCAST]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 8], sg_data = [8, 16]>, dims = [1]>} [1] : vector<32x128xf32> to vector<32xf32>

    %bcast = vector.multi_reduction <add>, %bcast1, %cst1 [0]: vector<4x32x128xf32> to vector<32x128xf32>
    %reduce = vector.multi_reduction <add>, %bcast, %cst [1] : vector<32x128xf32> to vector<32xf32>
    %mask = arith.constant dense<1>: vector<32xi1>
    %offset = vector.step : vector<32xindex>
    xegpu.store %reduce, %dst[%offset], %mask <{layout = #xegpu.slice<#xegpu.layout<sg_layout=[4, 8], sg_data=[8, 16]>, dims = [1]>}> : vector<32xf32>, memref<32xf32>, vector<32xindex>, vector<32xi1>
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: vector_nest_reduction_with_nest_slice_layout
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>, dims = [1]>} dense<0.000000e+00> : vector<32xf32>
// CHECK: %[[CST0:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>} dense<0.000000e+00> : vector<32x128xf32>
// CHECK: %[[TDESC:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<32x128xf32> -> !xegpu.tensor_desc<32x128xf32, #xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>>
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TDESC]][0, 0] <{layout = #xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>}>
// CHECK-SAME: -> vector<32x128xf32>
// CHECK: %[[BCAST1:.*]] = vector.broadcast %[[LOAD]] {layout_result_0 = #xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>} : vector<32x128xf32> to vector<4x32x128xf32>
// CHECK: %[[REDUCE1:.*]] = vector.multi_reduction <add>, %[[BCAST1]], %[[CST0]]
// CHECK-SAME: {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>} [0] : vector<4x32x128xf32> to vector<32x128xf32>
// CHECK: %[[REDUCE2:.*]] = vector.multi_reduction <add>, %[[REDUCE1]], %[[CST]]
// CHECK-SAME: {layout_result_0 = #xegpu.slice<#xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 16]>, dims = [0]>, dims = [1]>} [1] : vector<32x128xf32> to vector<32xf32>
// CHECK: %[[MASK:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 32]>, dims = [0]>, dims = [1]>} dense<true> : vector<32xi1>
// CHECK: %[[OFFSET:.*]] = vector.step {layout_result_0 = #xegpu.slice<#xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 32]>, dims = [0]>, dims = [1]>} : vector<32xindex>
// CHECK: xegpu.store %[[REDUCE2]], %{{.*}}[%[[OFFSET]]], %[[MASK]]
// CHECK-SAME: <{layout = #xegpu.slice<#xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 32]>, dims = [0]>, dims = [1]>}>
// CHECK-SAME: : vector<32xf32>, memref<32xf32>, vector<32xindex>, vector<32xi1>
  gpu.func @vector_nest_reduction_with_nest_slice_layout(%src: memref<32x128xf32>, %dst: memref<32xf32>) kernel attributes {known_block_size = array<i32: 1, 32, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<32xf32>
    %cst1 = arith.constant dense<0.000000e+00> : vector<32x128xf32>
    %tdesc_src = xegpu.create_nd_tdesc %src : memref<32x128xf32> -> !xegpu.tensor_desc<32x128xf32>
    %load = xegpu.load_nd %tdesc_src[0, 0] : !xegpu.tensor_desc<32x128xf32> -> vector<32x128xf32>
    %bcast1 = vector.broadcast %load: vector<32x128xf32> to vector<4x32x128xf32>
    %bcast = vector.multi_reduction <add>, %bcast1, %cst1 [0]: vector<4x32x128xf32> to vector<32x128xf32>
    %reduce = vector.multi_reduction <add>, %bcast, %cst [1] : vector<32x128xf32> to vector<32xf32>
    %mask = arith.constant dense<1>: vector<32xi1>
    %offset = vector.step : vector<32xindex>
    xegpu.store %reduce, %dst[%offset], %mask <{layout = #xegpu.slice<#xegpu.slice<#xegpu.layout<sg_layout = [1, 4, 8], sg_data = [4, 8, 32]>, dims = [0]>, dims = [1]>}> : vector<32xf32>, memref<32xf32>, vector<32xindex>, vector<32xi1>
    gpu.return
  }
}

// -----
#data_layout = #xegpu.layout<sg_layout = [1, 16], sg_data = [4, 16]>
gpu.module @test {
  // CHECK-LABEL: gpu.func @vector_reduction_preserve_round_robin_layout
  gpu.func @vector_reduction_preserve_round_robin_layout(%arg0: memref<2048xf32, 1>) kernel {
    // CHECK: %[[LOAD:.*]] = xegpu.load %arg0{{.*}} <{layout = #xegpu.layout<sg_layout = [1, 16], sg_data = [4, 16]>}> {{.*}} -> vector<8x256xf32>
    // CHECK: %[[RED:.*]] = vector.multi_reduction <add>, %[[LOAD]], {{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 16], sg_data = [4, 16]>, dims = [1]>} [1] : vector<8x256xf32> to vector<8xf32>
    %offset = arith.constant dense<0> : vector<8x256xindex>
    %offset2 = arith.constant dense<1024> : vector<8xindex>
    %acc = arith.constant dense<0.000000e+00> : vector<8xf32>
    %mask = arith.constant dense<true> : vector<8x256xi1>
    %mask2 = arith.constant dense<true> : vector<8xi1>
    %val = xegpu.load %arg0[%offset], %mask : memref<2048xf32, 1>, vector<8x256xindex>, vector<8x256xi1> -> vector<8x256xf32>
    %reduce = vector.multi_reduction <add>, %val, %acc [1] : vector<8x256xf32> to vector<8xf32>
    xegpu.store %reduce, %arg0[%offset2], %mask2 <{ layout = #xegpu.slice<#data_layout, dims = [1]> }> : vector<8xf32>, memref<2048xf32, 1>, vector<8xindex>, vector<8xi1>
    gpu.return
  }
}

// -----
gpu.module @test {
  // CHECK-LABEL: for_loop_dpas
  gpu.func @for_loop_dpas(%arg0: memref<2048x8192xf16>, %arg1: memref<8192x4096xf16>, %arg2: memref<2048x4096xf32>) kernel attributes {known_block_size = array<i32: 4, 1, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<128x128xf32>
    %c128 = arith.constant 128 : index
    %c8192 = arith.constant 8192 : index
    %c0 = arith.constant 0 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %0 = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%block_id_x]
    %1 = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%block_id_y]
    // CHECK: %2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (vector<128x128xf32>) {
    // CHECK-NEXT: xegpu.create_nd_tdesc %{{.*}} : memref<2048x8192xf16> ->
    // CHECK-SAME: !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>,
    // CHECK-SAME: #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 128]>>

    // CHECK-NEXT: xegpu.load_nd %{{.*}} <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 128]>}>

    // CHECK-NEXT: xegpu.create_nd_tdesc %{{.*}} : memref<8192x4096xf16> ->
    // CHECK-SAME: !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>,
    // CHECK-SAME: #xegpu.layout<sg_layout = [2, 2], sg_data = [128, 64]>>

    // CHECK-NEXT: xegpu.load_nd %6[%arg3, %block_id_y] <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [128, 64]>}>

    // CHECK-NEXT: xegpu.dpas %{{[^ ]+}}, %{{[^ ]+}}, %{{[^ ]+}} <{layout_a = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 128]>,
    // CHECK-SAME: layout_b = #xegpu.layout<sg_layout = [2, 2], sg_data = [128, 64]>,
    // CHECK-SAME: layout_cd = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 64]>}>
    // CHECK-SAME: : vector<128x128xf16>, vector<128x128xf16>, vector<128x128xf32> -> vector<128x128xf32>

    // CHECK-NEXT: scf.yield {layout_operand_0 = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 64]>} %{{.*}} : vector<128x128xf32>
    // CHECK-NEXT: } {layout_operand_3 = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 64]>, layout_result_0 = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 64]>}
    // CHECK: xegpu.store_nd %{{.*}} <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [64, 64]>}>

    %2 = scf.for %arg3 = %c0 to %c8192 step %c128 iter_args(%arg4 = %cst) -> (vector<128x128xf32>) {
      %4 = xegpu.create_nd_tdesc %arg0 : memref<2048x8192xf16> -> !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      %5 = xegpu.load_nd %4[%block_id_x, %arg3]  : !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<128x128xf16>
      %6 = xegpu.create_nd_tdesc %arg1 : memref<8192x4096xf16> -> !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      %7 = xegpu.load_nd %6[%arg3, %block_id_y]  : !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<128x128xf16>
      %8 = xegpu.dpas %5, %7, %arg4 : vector<128x128xf16>, vector<128x128xf16>, vector<128x128xf32> -> vector<128x128xf32>
      scf.yield %8 : vector<128x128xf32>
    }
    %3 = xegpu.create_nd_tdesc %arg2 : memref<2048x4096xf32> -> !xegpu.tensor_desc<128x128xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
    xegpu.store_nd %2, %3[%0, %1]  : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
    gpu.return
  }
}

// -----
gpu.module @test {
  // CHECK-LABEL: for_loop_dpas_k_broadcast
  gpu.func @for_loop_dpas_k_broadcast(%arg0: memref<2048x8192xf16>, %arg1: memref<8192x4096xf16>, %arg2: memref<2048x4096xf32>) kernel attributes {known_block_size = array<i32: 8, 1, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<128x128xf32>
    %c128 = arith.constant 128 : index
    %c8192 = arith.constant 8192 : index
    %c0 = arith.constant 0 : index
    %block_id_x = gpu.block_id  x
    %block_id_y = gpu.block_id  y
    %0 = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%block_id_x]
    %1 = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%block_id_y]
    %2 = scf.for %arg3 = %c0 to %c8192 step %c128 iter_args(%arg4 = %cst) -> (vector<128x128xf32>) {
      %4 = xegpu.create_nd_tdesc %arg0 : memref<2048x8192xf16> -> !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      %5 = xegpu.load_nd %4[%block_id_x, %arg3]  : !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<128x128xf16>
      %6 = xegpu.create_nd_tdesc %arg1 : memref<8192x4096xf16> -> !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      %7 = xegpu.load_nd %6[%arg3, %block_id_y]  : !xegpu.tensor_desc<128x128xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<128x128xf16>
      // CHECK: xegpu.dpas %{{.*}} <{layout_a = #xegpu.layout<sg_layout = [2, 4], sg_data = [64, 128]>, layout_b = #xegpu.layout<sg_layout = [2, 4], sg_data = [128, 32]>, layout_cd = #xegpu.layout<sg_layout = [2, 4], sg_data = [64, 32]>}> :
      %8 = xegpu.dpas %5, %7, %arg4 : vector<128x128xf16>, vector<128x128xf16>, vector<128x128xf32> -> vector<128x128xf32>
      scf.yield %8 : vector<128x128xf32>
    }
    %3 = xegpu.create_nd_tdesc %arg2 : memref<2048x4096xf32> -> !xegpu.tensor_desc<128x128xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
    xegpu.store_nd %2, %3[%0, %1]  : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
    gpu.return
  }
}


// -----
gpu.module @test {
  // CHECK-LABEL: dpas_small_k_broadcast
  gpu.func @dpas_small_k_broadcast(%arg0: memref<2048x8192xf16>, %arg1: memref<8192x4096xf16>, %arg2: memref<2048x4096xf32>) kernel attributes {known_block_size = array<i32: 8, 1, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<32x64xf32>
    %c16 = arith.constant 16 : index
    %c8192 = arith.constant 8192 : index
    %c0 = arith.constant 0 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %4 = xegpu.create_nd_tdesc %arg0 : memref<2048x8192xf16> -> !xegpu.tensor_desc<32x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %5 = xegpu.load_nd %4[%block_id_x, %c0]  : !xegpu.tensor_desc<32x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<32x16xf16>
    %6 = xegpu.create_nd_tdesc %arg1 : memref<8192x4096xf16> -> !xegpu.tensor_desc<16x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    // CHECK: xegpu.load_nd %{{.*}}[%{{.*}}, %{{.*}}] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16]>}> :
    %7 = xegpu.load_nd %6[%c0, %block_id_y]  : !xegpu.tensor_desc<16x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<16x64xf16>
    // CHECK: xegpu.dpas %{{.*}} <{layout_a = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16]>, layout_b = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16]>, layout_cd = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16]>}> :
    %8 = xegpu.dpas %5, %7, %cst : vector<32x16xf16>, vector<16x64xf16>, vector<32x64xf32> -> vector<32x64xf32>
    %3 = xegpu.create_nd_tdesc %arg2 : memref<2048x4096xf32> -> !xegpu.tensor_desc<32x64xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
    // CHECK: xegpu.store_nd %{{.*}} <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16]>}> :
    xegpu.store_nd %8, %3[%block_id_x, %block_id_y]  : vector<32x64xf32>, !xegpu.tensor_desc<32x64xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
    gpu.return
  }
}

// -----
gpu.module @xevm_module{
  // CHECK-LABEL: load_store_matrix
  gpu.func @load_store_matrix(%arg0: !xegpu.mem_desc<1x64x128xf32>, %sg_id_lt_2: i1) {
    %c0 = arith.constant 0 : index
    scf.if %sg_id_lt_2 {
      // CHECK: xegpu.load_matrix %{{.*}} <{layout = #xegpu.layout<sg_layout = [1, 4, 2], sg_data = [1, 8, 16]>}>
      %1 = xegpu.load_matrix %arg0[%c0, %c0, %c0] : !xegpu.mem_desc<1x64x128xf32>, index, index, index -> vector<1x32x32xf32>
      // CHECK: xegpu.store_matrix %{{.*}} <{layout = #xegpu.layout<sg_layout = [1, 4, 2], sg_data = [1, 8, 16]>}>
      xegpu.store_matrix %1, %arg0[%c0, %c0, %c0] <{layout = #xegpu.layout<sg_layout = [1, 4, 2], sg_data = [1, 8, 16]>}> : vector<1x32x32xf32>, !xegpu.mem_desc<1x64x128xf32>, index, index, index
    }
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: gpu.func @convert_layout
// CHECK-SAME: %[[ARG0:.*]]: !xegpu.mem_desc<32x128xf32>
  gpu.func @convert_layout(%arg0: !xegpu.mem_desc<32x128xf32>) {
    // CHECK: %[[C0:.*]] = arith.constant 0 : index
    %c0 = arith.constant 0 : index
    // CHECK: %[[V0:.*]] = xegpu.load_matrix %[[ARG0]][%[[C0]], %[[C0]]]
    // CHECK-SAME: layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [8, 16]>
    %1 = xegpu.load_matrix %arg0[%c0, %c0] : !xegpu.mem_desc<32x128xf32>, index, index -> vector<32x128xf32>
    %2 = xegpu.convert_layout %1
       <{target_layout = #xegpu.layout<sg_layout=[4, 8], sg_data=[8, 16]>}>
       : vector<32x128xf32>
    gpu.return
  }
}

// -----

gpu.module @test {
  // CHECK-LABEL: dpas_mx
  // CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>} dense<0.000000e+00> : vector<128x256xbf16>
  // CHECK: %[[T0:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<128x512xf8E5M2> -> !xegpu.tensor_desc<128x512xf8E5M2, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>>
  // CHECK: %[[T1:.*]] = xegpu.load_nd %[[T0]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<128x512xf8E5M2, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>> -> vector<128x512xf8E5M2>
  // CHECK: %[[T2:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<512x256xf8E5M2> -> !xegpu.tensor_desc<512x256xf8E5M2, #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 32]>>
  // CHECK: %[[T3:.*]] = xegpu.load_nd %[[T2]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 32]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<512x256xf8E5M2, #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 32]>> -> vector<512x256xf8E5M2>
  // CHECK: %[[T4:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<128x16xf8E8M0FNU> -> !xegpu.tensor_desc<128x16xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>
  // CHECK: %[[T5:.*]] = xegpu.load_nd %[[T4]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<128x16xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>> -> vector<128x16xf8E8M0FNU>
  // CHECK: %[[T6:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<16x256xf8E8M0FNU> -> !xegpu.tensor_desc<16x256xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>>
  // CHECK: %[[T7:.*]] = xegpu.load_nd %[[T6]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<16x256xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>> -> vector<16x256xf8E8M0FNU>
  // CHECK: %[[T8:.*]] = xegpu.dpas_mx %[[T1]], %[[T3]], %[[CST]] scale_a = %[[T5]] scale_b = %[[T7]]
  // CHECK-SAME: <{layout_a = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>, layout_a_scale = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>, layout_b = #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 32]>, layout_b_scale = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>, layout_cd = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>}> :
  // CHECK-SAME: (vector<128x512xf8E5M2>, vector<512x256xf8E5M2>, vector<128x256xbf16>, vector<128x16xf8E8M0FNU>, vector<16x256xf8E8M0FNU>) -> vector<128x256xbf16>
  // CHECK: %[[T9:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<128x256xbf16> -> !xegpu.tensor_desc<128x256xbf16, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>>
  // CHECK: xegpu.store_nd %[[T8]], %[[T9]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>}> : vector<128x256xbf16>, !xegpu.tensor_desc<128x256xbf16, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>>
  gpu.func @dpas_mx(%arg0: memref<128x512xf8E5M2>, %arg1: memref<512x256xf8E5M2>, %arg2: memref<128x256xbf16>,
      %arg3: memref<128x16xf8E8M0FNU>, %arg4: memref<16x256xf8E8M0FNU>) kernel attributes
      {known_block_size = array<i32: 1, 64, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<128x256xbf16>
    %tdesc_a = xegpu.create_nd_tdesc %arg0 : memref<128x512xf8E5M2> -> !xegpu.tensor_desc<128x512xf8E5M2>
    %load_a =  xegpu.load_nd %tdesc_a[0, 0] : !xegpu.tensor_desc<128x512xf8E5M2> -> vector<128x512xf8E5M2>
    %tdesc_b = xegpu.create_nd_tdesc %arg1 : memref<512x256xf8E5M2> -> !xegpu.tensor_desc<512x256xf8E5M2>
    %load_b =  xegpu.load_nd %tdesc_b[0, 0] : !xegpu.tensor_desc<512x256xf8E5M2> -> vector<512x256xf8E5M2>
    %tdesc_a_scale = xegpu.create_nd_tdesc %arg3 : memref<128x16xf8E8M0FNU> -> !xegpu.tensor_desc<128x16xf8E8M0FNU>
    %load_a_scale =  xegpu.load_nd %tdesc_a_scale[0, 0] : !xegpu.tensor_desc<128x16xf8E8M0FNU> -> vector<128x16xf8E8M0FNU>
    %tdesc_b_scale = xegpu.create_nd_tdesc %arg4 : memref<16x256xf8E8M0FNU> -> !xegpu.tensor_desc<16x256xf8E8M0FNU>
    %load_b_scale =  xegpu.load_nd %tdesc_b_scale[0, 0] : !xegpu.tensor_desc<16x256xf8E8M0FNU> -> vector<16x256xf8E8M0FNU>
    %dpas_mx = xegpu.dpas_mx %load_a, %load_b, %cst scale_a = %load_a_scale scale_b = %load_b_scale : (vector<128x512xf8E5M2>, vector<512x256xf8E5M2>, vector<128x256xbf16>, vector<128x16xf8E8M0FNU>, vector<16x256xf8E8M0FNU>) -> vector<128x256xbf16>
    %tdesc_cd = xegpu.create_nd_tdesc %arg2 : memref<128x256xbf16> -> !xegpu.tensor_desc<128x256xbf16>
    xegpu.store_nd %dpas_mx, %tdesc_cd[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 32]>}> : vector<128x256xbf16>, !xegpu.tensor_desc<128x256xbf16>
    gpu.return
  }
}

// -----

gpu.module @test {
  // CHECK-LABEL: dpas_mx_fp4
  // CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>} dense<0.000000e+00> : vector<128x128xf32>
  // CHECK: %[[T0:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<128x512xf4E2M1FN> -> !xegpu.tensor_desc<128x512xf4E2M1FN, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>>
  // CHECK: %[[T1:.*]] = xegpu.load_nd %[[T0]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<128x512xf4E2M1FN, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>> -> vector<128x512xf4E2M1FN>
  // CHECK: %[[T2:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<512x128xf4E2M1FN> -> !xegpu.tensor_desc<512x128xf4E2M1FN, #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 16]>>
  // CHECK: %[[T3:.*]] = xegpu.load_nd %[[T2]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 16]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<512x128xf4E2M1FN, #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 16]>> -> vector<512x128xf4E2M1FN>
  // CHECK: %[[T4:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<128x16xf8E8M0FNU> -> !xegpu.tensor_desc<128x16xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>
  // CHECK: %[[T5:.*]] = xegpu.load_nd %[[T4]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<128x16xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>> -> vector<128x16xf8E8M0FNU>
  // CHECK: %[[T6:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<16x128xf8E8M0FNU> -> !xegpu.tensor_desc<16x128xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>
  // CHECK: %[[T7:.*]] = xegpu.load_nd %[[T6]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> :
  // CHECK-SAME: !xegpu.tensor_desc<16x128xf8E8M0FNU, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>> -> vector<16x128xf8E8M0FNU>
  // CHECK: %[[T8:.*]] = xegpu.dpas_mx %[[T1]], %[[T3]], %[[CST]] scale_a = %[[T5]] scale_b = %[[T7]]
  // CHECK-SAME: <{layout_a = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 512]>, layout_a_scale = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>, layout_b = #xegpu.layout<sg_layout = [8, 8], sg_data = [512, 16]>, layout_b_scale = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>, layout_cd = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> :
  // CHECK-SAME: (vector<128x512xf4E2M1FN>, vector<512x128xf4E2M1FN>, vector<128x128xf32>, vector<128x16xf8E8M0FNU>, vector<16x128xf8E8M0FNU>) -> vector<128x128xf32>
  // CHECK: %[[T9:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>
  // CHECK: xegpu.store_nd %[[T8]], %[[T9]][0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>>
  gpu.func @dpas_mx_fp4(%arg0: memref<128x512xf4E2M1FN>, %arg1: memref<512x128xf4E2M1FN>, %arg2: memref<128x128xf32>,
      %arg3: memref<128x16xf8E8M0FNU>, %arg4: memref<16x128xf8E8M0FNU>) kernel attributes
      {known_block_size = array<i32: 1, 64, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<128x128xf32>
    %tdesc_a = xegpu.create_nd_tdesc %arg0 : memref<128x512xf4E2M1FN> -> !xegpu.tensor_desc<128x512xf4E2M1FN>
    %load_a =  xegpu.load_nd %tdesc_a[0, 0] : !xegpu.tensor_desc<128x512xf4E2M1FN> -> vector<128x512xf4E2M1FN>
    %tdesc_b = xegpu.create_nd_tdesc %arg1 : memref<512x128xf4E2M1FN> -> !xegpu.tensor_desc<512x128xf4E2M1FN>
    %load_b =  xegpu.load_nd %tdesc_b[0, 0] : !xegpu.tensor_desc<512x128xf4E2M1FN> -> vector<512x128xf4E2M1FN>
    %tdesc_a_scale = xegpu.create_nd_tdesc %arg3 : memref<128x16xf8E8M0FNU> -> !xegpu.tensor_desc<128x16xf8E8M0FNU>
    %load_a_scale =  xegpu.load_nd %tdesc_a_scale[0, 0] : !xegpu.tensor_desc<128x16xf8E8M0FNU> -> vector<128x16xf8E8M0FNU>
    %tdesc_b_scale = xegpu.create_nd_tdesc %arg4 : memref<16x128xf8E8M0FNU> -> !xegpu.tensor_desc<16x128xf8E8M0FNU>
    %load_b_scale =  xegpu.load_nd %tdesc_b_scale[0, 0] : !xegpu.tensor_desc<16x128xf8E8M0FNU> -> vector<16x128xf8E8M0FNU>
    %dpas_mx = xegpu.dpas_mx %load_a, %load_b, %cst scale_a = %load_a_scale scale_b = %load_b_scale : (vector<128x512xf4E2M1FN>, vector<512x128xf4E2M1FN>, vector<128x128xf32>, vector<128x16xf8E8M0FNU>, vector<16x128xf8E8M0FNU>) -> vector<128x128xf32>
    %tdesc_cd = xegpu.create_nd_tdesc %arg2 : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32>
    xegpu.store_nd %dpas_mx, %tdesc_cd[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}> : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32>
    gpu.return
  }
}

// -----
gpu.module @test {
  // CHECK-LABEL: sum_reduction_broadcast_transpose
  // CHECK-SAME: %[[ARG0:.*]]: memref<64x256xf16>
  // CHECK-SAME: %[[ARG1:.*]]: memref<64x32xf16>
  // CHECK:      %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>, dims = [1]>}
  // CHECK-SAME:    dense<0.000000e+00> : vector<64xf16>
  // CHECK:      %[[TDESC0:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<64x256xf16> -> !xegpu.tensor_desc<64x32xf16,
  // CHECK-SAME:    #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>>
  // CHECK:       %[[FOR:.*]] = scf.for %[[ARG2:.*]] = %{{.*}} iter_args(%[[ARG3:.*]] = %[[CST]]) -> (vector<64xf16>) {
  // CHECK:       %[[LOAD:.*]] = xegpu.load_nd %[[TDESC0]][0, %[[ARG2]]]
  // CHECK-SAME:    <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>}> :
  // CHECK-SAME:    !xegpu.tensor_desc<64x32xf16, #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>> -> vector<64x32xf16>
  // CHECK:       %[[REDUCE:.*]] = vector.multi_reduction <add>, %[[LOAD]], %[[ARG3]]
  // CHECK-SAME:    {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>, dims = [1]>} [1]
  // CHECK-SAME:    : vector<64x32xf16> to vector<64xf16>
  // CHECK:       scf.yield {layout_operand_0 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>, dims = [1]>} %[[REDUCE]] : vector<64xf16>
  // CHECK:       } {layout_operand_3 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>, dims = [1]>, layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16], order = [1, 0]>, dims = [1]>}
  // CHECK:       %[[BCAST:.*]] = vector.broadcast %[[FOR]] {layout_result_0 = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16], order = [0, 1]>}
  // CHECK-SAME:    : vector<64xf16> to vector<32x64xf16>
  // CHECK:       %[[TRANS:.*]] = vector.transpose %[[BCAST]], [1, 0] {layout_result_0 = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16]>}
  // CHECK-SAME:    : vector<32x64xf16> to vector<64x32xf16>
  // CHECK:       %[[TDESC1:.*]] = xegpu.create_nd_tdesc %[[ARG1]] : memref<64x32xf16> ->
  // CHECK-SAME:    !xegpu.tensor_desc<64x32xf16, #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16]>>
  // CHECK:       xegpu.store_nd %[[TRANS]], %[[TDESC1]][0, 0] <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16]>}>
  // CHECK-SAME:    : vector<64x32xf16>, !xegpu.tensor_desc<64x32xf16, #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16]>>
  gpu.func @sum_reduction_broadcast_transpose(%input: memref<64x256xf16>, %output: memref<64x32xf16>) kernel attributes {known_block_size = array<i32: 1, 32, 16>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c256 = arith.constant 256 : index
    %init = arith.constant dense<0.000000e+00> : vector<64xf16>
    %tdesc_input = xegpu.create_nd_tdesc %input : memref<64x256xf16> -> !xegpu.tensor_desc<64x32xf16>
    %result = scf.for %i = %c0 to %c256 step %c32 iter_args(%acc = %init) -> (vector<64xf16>) {
      %loaded = xegpu.load_nd %tdesc_input[0, %i] : !xegpu.tensor_desc<64x32xf16> -> vector<64x32xf16>
      %reduced = vector.multi_reduction <add>, %loaded, %acc [1] : vector<64x32xf16> to vector<64xf16>
      scf.yield %reduced : vector<64xf16>
    }
    %broadcasted = vector.broadcast %result : vector<64xf16> to vector<32x64xf16>
    %transposed = vector.transpose %broadcasted, [1, 0] : vector<32x64xf16> to vector<64x32xf16>
    %tdesc_output = xegpu.create_nd_tdesc %output : memref<64x32xf16> -> !xegpu.tensor_desc<64x32xf16>
    xegpu.store_nd %transposed, %tdesc_output[0, 0] <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 16]>}> : vector<64x32xf16>, !xegpu.tensor_desc<64x32xf16>
    gpu.return
  }
}

// -----
gpu.module @test {
  // CHECK-LABEL: reduce_split_transpose
  // CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [8, 1, 1], sg_data = [8, 8, 8], order = [2, 1, 0]>, dims = [2]>}
  // CHECK: xegpu.create_nd_tdesc {{.*}} -> !xegpu.tensor_desc<64x64xf16, #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64], order = [1, 0]>>
  // CHECK: %[[SPLIT:.*]] = vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [8, 1, 1], sg_data = [8, 8, 8], order = [2, 1, 0]>} : vector<64x64xf16> to vector<64x8x8xf16>
  // CHECK: vector.multi_reduction <maximumf>, %[[SPLIT]], %[[CST]] {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [8, 1, 1], sg_data = [8, 8, 8], order = [2, 1, 0]>, dims = [2]>} [2] : vector<64x8x8xf16> to vector<64x8xf16>
  // CHECK: vector.transpose %{{.*}}, [1, 0] {layout_result_0 = #xegpu.layout<sg_layout = [1, 8], sg_data = [8, 8], order = [0, 1]>} : vector<64x8xf16> to vector<8x64xf16>
  gpu.func @reduce_split_transpose(%input: memref<64x64xf16>, %output: memref<8x64xf16>) kernel attributes {known_block_size = array<i32: 1, 32, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<64x8xf16>
    %tdesc_input = xegpu.create_nd_tdesc %input : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %loaded = xegpu.load_nd %tdesc_input[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    %split = vector.shape_cast %loaded : vector<64x64xf16> to vector<64x8x8xf16>
    %reduced = vector.multi_reduction <maximumf>, %split, %cst [2] : vector<64x8x8xf16> to vector<64x8xf16>
    %transposed = vector.transpose %reduced, [1, 0] : vector<64x8xf16> to vector<8x64xf16>
    %tdesc_output = xegpu.create_nd_tdesc %output : memref<8x64xf16> -> !xegpu.tensor_desc<8x64xf16>
    xegpu.store_nd %transposed, %tdesc_output[0, 0] <{layout = #xegpu.layout<sg_layout = [1, 8], sg_data = [8, 8], order = [0, 1]>}> : vector<8x64xf16>, !xegpu.tensor_desc<8x64xf16>
    gpu.return
  }
}

// -----
// The store layout splits each 32-element block between two subgroups, which
// no 2D source layout can express. The subgroups move to dim 1 instead; a later
// convert_layout produces the store layout.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_split_strided_sg(
// CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [16, 512]>}>
// CHECK: vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [2, 2, 1], sg_data = [16, 16, 32]>} : vector<32x1024xbf16> to vector<32x32x32xbf16>
  gpu.func @shape_cast_split_strided_sg(%src: memref<32x1024xbf16>, %dst: memref<32x32x32xbf16>) kernel {
    %t = xegpu.create_nd_tdesc %src : memref<32x1024xbf16> -> !xegpu.tensor_desc<32x1024xbf16>
    %x = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<32x1024xbf16> -> vector<32x1024xbf16>
    %blk = vector.shape_cast %x : vector<32x1024xbf16> to vector<32x32x32xbf16>
    %td = xegpu.create_nd_tdesc %dst : memref<32x32x32xbf16> -> !xegpu.tensor_desc<32x32x32xbf16>
    xegpu.store_nd %blk, %td[0, 0, 0] <{layout = #xegpu.layout<sg_layout = [2, 1, 2], sg_data = [16, 32, 16]>}> : vector<32x32x32xbf16>, !xegpu.tensor_desc<32x32x32xbf16>
    gpu.return
  }
}

// -----
// The store layout splits each 32-element block among four subgroups. Moving
// them outward spreads them over both dims of the group; the new layout drops
// the store's non-row-major order, under which they would not collapse.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_split_strided_sg_order(
// CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16]>}>
// CHECK: vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [2, 2, 2], sg_data = [16, 1, 16]>} : vector<32x64xf16> to vector<32x2x32xf16>
  gpu.func @shape_cast_split_strided_sg_order(%src: memref<32x64xf16>, %dst: memref<32x2x32xf16>) kernel {
    %t = xegpu.create_nd_tdesc %src : memref<32x64xf16> -> !xegpu.tensor_desc<32x64xf16>
    %x = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<32x64xf16> -> vector<32x64xf16>
    %blk = vector.shape_cast %x : vector<32x64xf16> to vector<32x2x32xf16>
    %td = xegpu.create_nd_tdesc %dst : memref<32x2x32xf16> -> !xegpu.tensor_desc<32x2x32xf16>
    xegpu.store_nd %blk, %td[0, 0, 0] <{layout = #xegpu.layout<sg_layout = [2, 1, 4], sg_data = [16, 2, 8], order = [1, 2, 0]>}> : vector<32x2x32xf16>, !xegpu.tensor_desc<32x2x32xf16>
    gpu.return
  }
}

// -----
// The two subgroups along dim 2 of the store layout hold the whole block, so
// they are copies and the layout collapses as is.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_split_replicated_sg(
// CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [16, 1024]>}>
// CHECK: vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [2, 1, 2], sg_data = [16, 32, 32]>} : vector<32x1024xbf16> to vector<32x32x32xbf16>
  gpu.func @shape_cast_split_replicated_sg(%src: memref<32x1024xbf16>, %dst: memref<32x32x32xbf16>) kernel {
    %t = xegpu.create_nd_tdesc %src : memref<32x1024xbf16> -> !xegpu.tensor_desc<32x1024xbf16>
    %x = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<32x1024xbf16> -> vector<32x1024xbf16>
    %blk = vector.shape_cast %x : vector<32x1024xbf16> to vector<32x32x32xbf16>
    %td = xegpu.create_nd_tdesc %dst : memref<32x32x32xbf16> -> !xegpu.tensor_desc<32x32x32xbf16>
    xegpu.store_nd %blk, %td[0, 0, 0] <{layout = #xegpu.layout<sg_layout = [2, 1, 2], sg_data = [16, 32, 32]>}> : vector<32x32x32xbf16>, !xegpu.tensor_desc<32x32x32xbf16>
    gpu.return
  }
}

// -----
// Subgroup c owns columns [8c, 8c + 8) of each of the three blocks. The
// collapsed sg_data = [16, 8] gives it the same columns round-robin, so the
// layout is kept.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_split_repeated_sg(
// CHECK: %[[LOAD:.*]] = xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 8]>}>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] {layout_result_0 = #xegpu.layout<sg_layout = [2, 1, 4], sg_data = [16, 1, 8]>}
// CHECK: xegpu.store_nd %[[CAST]], {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 1, 4], sg_data = [16, 1, 8]>}>
  gpu.func @shape_cast_split_repeated_sg(%src: memref<32x96xbf16>, %dst: memref<32x3x32xbf16>) kernel {
    %src_desc = xegpu.create_nd_tdesc %src : memref<32x96xbf16> -> !xegpu.tensor_desc<32x96xbf16>
    %data = xegpu.load_nd %src_desc[0, 0] : !xegpu.tensor_desc<32x96xbf16> -> vector<32x96xbf16>
    %cast = vector.shape_cast %data : vector<32x96xbf16> to vector<32x3x32xbf16>
    %dst_desc = xegpu.create_nd_tdesc %dst : memref<32x3x32xbf16> -> !xegpu.tensor_desc<32x3x32xbf16>
    xegpu.store_nd %cast, %dst_desc[0, 0, 0] <{layout = #xegpu.layout<sg_layout = [2, 1, 4], sg_data = [16, 1, 8]>}> : vector<32x3x32xbf16>, !xegpu.tensor_desc<32x3x32xbf16>
    gpu.return
  }
}

// -----
// shape_cast collapse: all src dims fold into a single innermost dst dim.
// srcShape=[8, 16, 32], resShape=[4096], consumer sg_layout=[8],
// sg_data=[512]
// sg_layout outer-to-inner: dim0 take=min(8, 8)=8 (rem=1) -> [8, 1, 1].
// sg_data innermost-first, capped per dim by srcShape[d]/sgLayout[d]:
//   dim2 cap=32/1=32, take=32 (rem=16); dim1 cap=16/1=16, take=16 (rem=1)
//   -> [1, 16, 32].
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_innermost(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [8, 1, 1], sg_data = [1, 16, 32]>} dense<0.000000e+00> : vector<8x16x32xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<sg_layout = [8], sg_data = [512]>} : vector<8x16x32xf16> to vector<4096xf16>
  gpu.func @shape_cast_collapse_innermost(%dst: memref<4096xf16>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<8x16x32xf16>
    %0 = vector.shape_cast %cst : vector<8x16x32xf16> to vector<4096xf16>
    %mask = arith.constant dense<true> : vector<4096xi1>
    %offsets = vector.step : vector<4096xindex>
    xegpu.store %0, %dst[%offsets], %mask <{layout = #xegpu.layout<sg_layout = [8], sg_data = [512]>}> : vector<4096xf16>, memref<4096xf16>, vector<4096xindex>, vector<4096xi1>
    gpu.return
  }
}

// -----
// shape_cast collapse where sg_layout exceeds the size of the outermost src
// dim, so it spills inward across multiple src dims.
// srcShape=[2, 8, 32], resShape=[512], consumer sg_layout=[16], sg_data=[32]
// sg_layout outer-to-inner: dim0 take=min(16, 2)=2 (rem=8);
//   dim1 take=min(8, 8)=8 (rem=1) -> [2, 8, 1].
// sg_data innermost-first, capped per dim by srcShape[d]/sgLayout[d]:
//   dim2 cap=32/1=32, take=32 (rem=1) -> [1, 1, 32].
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_sg_layout_spill_inward(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [2, 8, 1], sg_data = [1, 1, 32]>} dense<0.000000e+00> : vector<2x8x32xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<sg_layout = [16], sg_data = [32]>} : vector<2x8x32xf16> to vector<512xf16>
  gpu.func @shape_cast_collapse_sg_layout_spill_inward(%dst: memref<512xf16>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<2x8x32xf16>
    %0 = vector.shape_cast %cst : vector<2x8x32xf16> to vector<512xf16>
    %mask = arith.constant dense<true> : vector<512xi1>
    %offsets = vector.step : vector<512xindex>
    xegpu.store %0, %dst[%offsets], %mask <{layout = #xegpu.layout<sg_layout = [16], sg_data = [32]>}> : vector<512xf16>, memref<512xf16>, vector<512xindex>, vector<512xi1>
    gpu.return
  }
}

// -----
// shape_cast collapse with multiple non-trivial groups: every dst dim
// collapses >=2 src dims, exercising the general matchDimCollapse path.
// srcShape=[2, 4, 8, 16], resShape=[8, 128], consumer sg_layout=[2, 4],
// sg_data=[4, 32]
//  - dst[0]=8 collapses src[0, 1]: sg_layout outer-to-inner over [0, 1]:
//      dim0 take=min(2, 2)=2 (rem=1) -> [2, 1, _, _]; sg_data innermost-first:
//      dim1 cap=4/1=4, take=4 (rem=1) -> [1, 4, _, _].
//  - dst[1]=128 collapses src[2, 3]: sg_layout outer-to-inner: dim2 take=
//      min(4, 8)=4 (rem=1) -> [_, _, 4, 1]; sg_data innermost-first: dim3
//      cap=16/1=16, take=16 (rem=2); dim2 cap=8/4=2, take=2 (rem=1)
//      -> [_, _, 2, 16].
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_multi_groups(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [2, 1, 4, 1], sg_data = [1, 4, 2, 16]>} dense<0.000000e+00> : vector<2x4x8x16xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<sg_layout = [2, 4], sg_data = [4, 32]>} : vector<2x4x8x16xf16> to vector<8x128xf16>
  gpu.func @shape_cast_collapse_multi_groups(%dst: memref<8x128xf16>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<2x4x8x16xf16>
    %0 = vector.shape_cast %cst : vector<2x4x8x16xf16> to vector<8x128xf16>
    %tdesc = xegpu.create_nd_tdesc %dst : memref<8x128xf16> -> !xegpu.tensor_desc<8x128xf16>
    xegpu.store_nd %0, %tdesc[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [4, 32]>}> : vector<8x128xf16>, !xegpu.tensor_desc<8x128xf16>
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_replicated(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [2, 2, 1], sg_data = [8, 8, 8]>} dense<0.000000e+00> : vector<16x8x8xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<sg_layout = [2, 2], sg_data = [8, 64]>} : vector<16x8x8xf16> to vector<16x64xf16>
  gpu.func @shape_cast_collapse_replicated(%dst: memref<16x64xf16>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<16x8x8xf16>
    %0 = vector.shape_cast %cst : vector<16x8x8xf16> to vector<16x64xf16>
    %tdesc = xegpu.create_nd_tdesc %dst : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
    xegpu.store_nd %0, %tdesc[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [8, 64]>}> : vector<16x64xf16>, !xegpu.tensor_desc<16x64xf16>
    gpu.return
  }
}

// -----
// Four replicas of a 24-element dim expanded to 3x8: they all go on the outer
// new dim, even though it has only 3 elements.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_replicated_uneven(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [2, 4, 1], sg_data = [8, 3, 8]>}
// CHECK: vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<sg_layout = [2, 4], sg_data = [8, 24]>} : vector<16x3x8xf16> to vector<16x24xf16>
  gpu.func @shape_cast_collapse_replicated_uneven(%dst: memref<16x24xf16>) kernel {
    %cst = arith.constant dense<0.0> : vector<16x3x8xf16>
    %cast = vector.shape_cast %cst : vector<16x3x8xf16> to vector<16x24xf16>
    %desc = xegpu.create_nd_tdesc %dst : memref<16x24xf16> -> !xegpu.tensor_desc<16x24xf16>
    xegpu.store_nd %cast, %desc[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [8, 24]>}> : vector<16x24xf16>, !xegpu.tensor_desc<16x24xf16>
    gpu.return
  }
}

// -----
// shape_cast collapse [2, 16] -> [32] with sg_layout=[4], sg_data=[4]:
// the 4 subgroups wrap around onto the fast innermost dim.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_sg_wraparound(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<sg_layout = [1, 4], sg_data = [1, 4]>} dense<0.000000e+00> : vector<2x16xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<sg_layout = [4], sg_data = [4]>} : vector<2x16xf16> to vector<32xf16>
  gpu.func @shape_cast_collapse_sg_wraparound(%dst: memref<32xf16>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<2x16xf16>
    %0 = vector.shape_cast %cst : vector<2x16xf16> to vector<32xf16>
    %mask = arith.constant dense<true> : vector<32xi1>
    %offsets = vector.step : vector<32xindex>
    xegpu.store %0, %dst[%offsets], %mask <{layout = #xegpu.layout<sg_layout = [4], sg_data = [4]>}> : vector<32xf16>, memref<32xf16>, vector<32xindex>, vector<32xi1>
    gpu.return
  }
}

// -----
gpu.module @test {
  // Self-derived sg layout: 256 threads / 16 = 16 subgroups, sg_data = 16.
  // CHECK-LABEL: store_scatter
  gpu.func @store_scatter(%dest: memref<256xf16>) kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %val = arith.constant dense<25.5> : vector<256xf16>
    %offset = arith.constant dense<0> : vector<256xindex>
    %mask = arith.constant dense<1> : vector<256xi1>
    // CHECK: xegpu.store %{{.*}}, %{{.*}}[%{{.*}}], %{{.*}} <{l1_hint = #xegpu.cache_hint<cached>, layout = #xegpu.layout<sg_layout = [16], sg_data = [16]>}>
    // CHECK-SAME: : vector<256xf16>, memref<256xf16>, vector<256xindex>, vector<256xi1>
    xegpu.store %val, %dest[%offset], %mask <{l1_hint = #xegpu.cache_hint<cached>}>
      : vector<256xf16>, memref<256xf16>, vector<256xindex>, vector<256xi1>
    gpu.return
  }
}

// -----
gpu.module @test {
  // Self-derived sg layout: 512 threads / 16 = 32 subgroups, most balanced
  // factorization [4, 8] over [64, 128] -> sg_data [16, 16].
  // CHECK-LABEL: store_matrix
  gpu.func @store_matrix(%mem: !xegpu.mem_desc<64x128xf16>, %val: vector<64x128xf16>) kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
    %c0 = arith.constant 0 : index
    // CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}] <{layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [16, 16]>}>
    // CHECK-SAME: : vector<64x128xf16>, !xegpu.mem_desc<64x128xf16>, index, index
    xegpu.store_matrix %val, %mem[%c0, %c0] : vector<64x128xf16>, !xegpu.mem_desc<64x128xf16>, index, index
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: gpu.func @transpose_3d_order_remap(
// CHECK: %[[TD_LD:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<32x2x32xf16> ->
// CHECK-SAME: !xegpu.tensor_desc<32x2x32xf16, #xegpu.layout<sg_layout = [1, 2, 2], sg_data = [32, 1, 16], order = [0, 2, 1]>>
// CHECK: %[[LD:.*]] = xegpu.load_nd %[[TD_LD]][%{{.*}}] <{layout = #xegpu.layout<sg_layout = [1, 2, 2], sg_data = [32, 1, 16], order = [0, 2, 1]>}>
// CHECK: %[[TR:.*]] = vector.transpose %[[LD]], [1, 0, 2] {layout_result_0 = #xegpu.layout<sg_layout = [2, 1, 2], sg_data = [1, 32, 16], order = [1, 2, 0]>}
// CHECK-SAME: : vector<32x2x32xf16> to vector<2x32x32xf16>
  gpu.func @transpose_3d_order_remap(%src: memref<32x2x32xf16>, %dst: memref<2x32x32xf16>) kernel {
    %c0 = arith.constant 0 : index
    %td_in = xegpu.create_nd_tdesc %src : memref<32x2x32xf16> -> !xegpu.tensor_desc<32x2x32xf16>
    %ld = xegpu.load_nd %td_in[%c0, %c0, %c0] : !xegpu.tensor_desc<32x2x32xf16> -> vector<32x2x32xf16>
    %tr = vector.transpose %ld, [1, 0, 2] : vector<32x2x32xf16> to vector<2x32x32xf16>
    %td_out = xegpu.create_nd_tdesc %dst : memref<2x32x32xf16> -> !xegpu.tensor_desc<2x32x32xf16>
    xegpu.store_nd %tr, %td_out[%c0, %c0, %c0] <{layout = #xegpu.layout<sg_layout = [2, 1, 2], sg_data = [1, 32, 16], order = [1, 2, 0]>}> : vector<2x32x32xf16>, !xegpu.tensor_desc<2x32x32xf16>
    gpu.return
  }
}

// -----
// Forward layout fill: %sum is a loop-carried value whose only consumer is the
// next iteration (via iter_arg %acc), so backward propagation from anchor ops
// never reaches it. The local forward pass derives its layout from the operand
// %acc (elementwise rule), and the scf.for's second result / yield inherit it.
gpu.module @test {
// CHECK-LABEL: gpu.func @forward_fill_loop_carried(
gpu.func @forward_fill_loop_carried(%arg0: memref<128x64xf16>, %arg1: memref<64x64xf16>, %arg2: memref<128x64xf32>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %cst = arith.constant dense<0.000000e+00> : vector<128x64xf32>
  %cst_0 = arith.constant dense<0.000000e+00> : vector<128xf32>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
  %1 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}> : !xegpu.tensor_desc<128x64xf16> -> vector<128x64xf16>
  %2 = xegpu.create_nd_tdesc %arg1 : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
  %3 = xegpu.load_nd %2[%c0, %c0] <{layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [64, 64]>}> : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
  // CHECK: scf.for
  %4:2 = scf.for %arg4 = %c0 to %c128 step %c64 iter_args(%acc0 = %cst, %acc = %cst_0) -> (vector<128x64xf32>, vector<128xf32>) {
    %8 = xegpu.dpas %1, %3, %acc0 <{layout_a = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>, layout_b = #xegpu.layout<sg_layout = [1, 1], sg_data = [64, 64]>, layout_cd = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}> : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
    %9 = vector.broadcast %acc : vector<128xf32> to vector<64x128xf32>
    %10 = vector.transpose %9, [1, 0] : vector<64x128xf32> to vector<128x64xf32>
    %11 = arith.mulf %8, %10 : vector<128x64xf32>
    // The forward pass assigns %sum a layout inherited from %acc.
    // CHECK: arith.addf
    // CHECK-SAME: layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 8], sg_data = [64, 16], order = [0, 1]>, dims = [0]>
    %sum = arith.addf %acc, %acc : vector<128xf32>
    scf.yield %11, %sum : vector<128x64xf32>, vector<128xf32>
  }
  // The loop's second result, which has no consumer, takes the layout of %sum.
  // CHECK: } {layout_operand_3 = {{.*}}, layout_result_1 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 8], sg_data = [64, 16], order = [0, 1]>, dims = [0]>}
  %5 = xegpu.create_nd_tdesc %arg2 : memref<128x64xf32> -> !xegpu.tensor_desc<128x64xf32>
  xegpu.store_nd %4#0, %5[%c0, %c0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}> : vector<128x64xf32>, !xegpu.tensor_desc<128x64xf32>
  gpu.return
}
}

// -----
// Nothing requests a layout of %sum: the iter_arg %acc is used only by the
// addf, and the loop result %4#1 has no users. Forward fill gives %sum the
// layout of %8, and the loop result takes the layout of the yielded value.
gpu.module @test {
// CHECK-LABEL: gpu.func @forward_fill_unrequested_loop_carried(
// CHECK: scf.for
// CHECK:   arith.addf {{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}
// CHECK: } {{{.*}}layout_result_1 = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}
gpu.func @forward_fill_unrequested_loop_carried(%arg0: memref<128x64xf16>, %arg1: memref<64x64xf16>, %arg2: memref<128x64xf32>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %cst = arith.constant dense<0.000000e+00> : vector<128x64xf32>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
  %1 = xegpu.load_nd %0[%c0, %c0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}> : !xegpu.tensor_desc<128x64xf16> -> vector<128x64xf16>
  %2 = xegpu.create_nd_tdesc %arg1 : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
  %3 = xegpu.load_nd %2[%c0, %c0] <{layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [64, 64]>}> : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
  %4:2 = scf.for %i = %c0 to %c128 step %c64 iter_args(%acc0 = %cst, %acc = %cst) -> (vector<128x64xf32>, vector<128x64xf32>) {
    %8 = xegpu.dpas %1, %3, %acc0 <{layout_a = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>, layout_b = #xegpu.layout<sg_layout = [1, 1], sg_data = [64, 64]>, layout_cd = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}> : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
    %sum = arith.addf %acc, %8 : vector<128x64xf32>
    scf.yield %8, %sum : vector<128x64xf32>, vector<128x64xf32>
  }
  %5 = xegpu.create_nd_tdesc %arg2 : memref<128x64xf32> -> !xegpu.tensor_desc<128x64xf32>
  xegpu.store_nd %4#0, %5[%c0, %c0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [16, 64]>}> : vector<128x64xf32>, !xegpu.tensor_desc<128x64xf32>
  gpu.return
}
}

// -----

// 8x16xf16 over 8 subgroups leaves 1x16 per subgroup; the store falls back to
// a 1x16 block instead of failing on the largest one (8x16).
gpu.module @test {
  // CHECK-LABEL: store_nd_fallback_1x16
  gpu.func @store_nd_fallback_1x16(%arg0: memref<2048x8192xf16>) kernel attributes {known_block_size = array<i32: 8, 1, 16>} {
    %cst = arith.constant dense<0.000000e+00> : vector<8x16xf16>
    %c0 = arith.constant 0 : index
    // CHECK: xegpu.store_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [1, 16]>}>
    %tdesc = xegpu.create_nd_tdesc %arg0 : memref<2048x8192xf16> -> !xegpu.tensor_desc<8x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %loaded = xegpu.load_nd %tdesc[%c0, %c0]  : !xegpu.tensor_desc<8x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<8x16xf16>
    %loaded_add = arith.addf %loaded, %cst : vector<8x16xf16>
    xegpu.store_nd %loaded_add, %tdesc[%c0, %c0]  : vector<8x16xf16>, !xegpu.tensor_desc<8x16xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    gpu.return
  }
}

// -----

// 64x16 C over 32 subgroups leaves 2 rows per subgroup, fewer than the largest
// DPAS repeat count (M = 8) and the largest store block (8x16). DPAS falls back
// to M = 2 so that A, B and C/D still share a subgroup layout, and the store
// falls back to a 2x16 block.
gpu.module @test {
  // CHECK-LABEL: dpas_fallback_small_m
  gpu.func @dpas_fallback_small_m(%a: memref<64x16xf16>, %b: memref<16x16xf16>, %d: memref<64x16xf32>) kernel attributes
      {known_block_size = array<i32: 512, 1, 1>} {
    // CHECK: xegpu.dpas
    // CHECK-SAME: <{layout_a = #xegpu.layout<sg_layout = [32, 1], sg_data = [2, 16]>,
    // CHECK-SAME: layout_b = #xegpu.layout<sg_layout = [32, 1], sg_data = [16, 16]>,
    // CHECK-SAME: layout_cd = #xegpu.layout<sg_layout = [32, 1], sg_data = [2, 16]>}>
    // CHECK: xegpu.store_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [32, 1], sg_data = [2, 16]>}>
    %ta = xegpu.create_nd_tdesc %a : memref<64x16xf16> -> !xegpu.tensor_desc<64x16xf16>
    %va = xegpu.load_nd %ta[0, 0] : !xegpu.tensor_desc<64x16xf16> -> vector<64x16xf16>
    %tb = xegpu.create_nd_tdesc %b : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16>
    %vb = xegpu.load_nd %tb[0, 0] : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
    %res = xegpu.dpas %va, %vb : vector<64x16xf16>, vector<16x16xf16> -> vector<64x16xf32>
    %td = xegpu.create_nd_tdesc %d : memref<64x16xf32> -> !xegpu.tensor_desc<64x16xf32>
    xegpu.store_nd %res, %td[0, 0] : vector<64x16xf32>, !xegpu.tensor_desc<64x16xf32>
    gpu.return
  }
}

// -----

// A shape_cast that splits dim 0 into two dims, followed by another dim: the
// source layout collapses both split dims back into dim 0.
gpu.module @test {
  // CHECK-LABEL: shape_cast_split_leading_dim
  gpu.func @shape_cast_split_leading_dim(%src: memref<32x64xf32>, %dst: memref<1xf32>) kernel attributes
      {known_block_size = array<i32: 512, 1, 1>} {
    // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [32, 1], sg_data = [1, 64]>}>
    // CHECK: vector.shape_cast {{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [8, 4, 1], sg_data = [1, 1, 64]>}
    %c0 = arith.constant 0 : index
    %t = xegpu.create_nd_tdesc %src : memref<32x64xf32> -> !xegpu.tensor_desc<32x64xf32>
    %x = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<32x64xf32> -> vector<32x64xf32>
    %x3 = vector.shape_cast %x : vector<32x64xf32> to vector<8x4x64xf32>
    %i1 = arith.constant dense<0.0> : vector<8x4xf32>
    %r1 = vector.multi_reduction <add>, %x3, %i1 [2] : vector<8x4x64xf32> to vector<8x4xf32>
    %z = arith.constant 0.0 : f32
    %s = vector.multi_reduction <add>, %r1, %z [0, 1] : vector<8x4xf32> to f32
    memref.store %s, %dst[%c0] : memref<1xf32>
    gpu.return
  }
}

// -----

// A dpas that specifies only layout_cd gets A / B layouts sharing its sg_layout
// and M / N sg_data, with K broadcast.
gpu.module @test {
  // CHECK-LABEL: gpu.func @dpas_ab_from_cd
  // CHECK: xegpu.dpas
  // CHECK-SAME: layout_a = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32], order = [0, 1]>
  // CHECK-SAME: layout_b = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32], order = [0, 1]>
  // CHECK-SAME: layout_cd = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32], order = [0, 1]>
  gpu.func @dpas_ab_from_cd() kernel {
    %a = arith.constant dense<1.0> : vector<128x32xf16>
    %b = arith.constant dense<2.0> : vector<32x128xf16>
    %d = xegpu.dpas %a, %b <{layout_cd = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32], order = [0, 1]>}>
      : vector<128x32xf16>, vector<32x128xf16> -> vector<128x128xf32>
    gpu.return
  }

  // CHECK-LABEL: gpu.func @dpas_ab_from_cd_batch
  // CHECK: xegpu.dpas
  // CHECK-SAME: layout_a = #xegpu.layout<sg_layout = [2, 2, 2], sg_data = [1, 32, 32]>
  // CHECK-SAME: layout_b = #xegpu.layout<sg_layout = [2, 2, 2], sg_data = [1, 32, 32]>
  gpu.func @dpas_ab_from_cd_batch() kernel {
    %a = arith.constant dense<1.0> : vector<2x64x32xf16>
    %b = arith.constant dense<2.0> : vector<2x32x64xf16>
    %d = xegpu.dpas %a, %b <{layout_cd = #xegpu.layout<sg_layout = [2, 2, 2], sg_data = [1, 32, 32]>}>
      : vector<2x64x32xf16>, vector<2x32x64xf16> -> vector<2x64x64xf32>
    gpu.return
  }
}

// -----

// Only dim 1 of the split group [1, 2] is distributed, so dim 0 sitting
// between dims 1 and 2 in the order does not prevent the collapse.
gpu.module @test {
  // CHECK-LABEL: shape_cast_split_explicit_order
  gpu.func @shape_cast_split_explicit_order(%src: memref<32x1024xbf16>, %dst: memref<32x32x32xbf16>) kernel {
    // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [16, 512], order = [1, 0]>}>
    // CHECK: vector.shape_cast {{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [2, 2, 1], sg_data = [16, 16, 32], order = [1, 0, 2]>}
    %src_desc = xegpu.create_nd_tdesc %src : memref<32x1024xbf16> -> !xegpu.tensor_desc<32x1024xbf16>
    %data = xegpu.load_nd %src_desc[0, 0] : !xegpu.tensor_desc<32x1024xbf16> -> vector<32x1024xbf16>
    %cast = vector.shape_cast %data : vector<32x1024xbf16> to vector<32x32x32xbf16>
    %dst_desc = xegpu.create_nd_tdesc %dst : memref<32x32x32xbf16> -> !xegpu.tensor_desc<32x32x32xbf16>
    xegpu.store_nd %cast, %dst_desc[0, 0, 0] <{layout = #xegpu.layout<sg_layout = [2, 2, 1], sg_data = [16, 16, 32], order = [1, 0, 2]>}> : vector<32x32x32xbf16>, !xegpu.tensor_desc<32x32x32xbf16>
    gpu.return
  }
}

// -----

// A load_nd that specifies only inst_data keeps it on the consumer's subgroup
// layout, or on a grid chosen to fit it if there is no consumer.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_inst_data_reuses_consumer_grid
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64], inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
  gpu.func @load_inst_data_reuses_consumer_grid(%src: memref<64x64xf16>, %dst: memref<64x64xf16>) kernel {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64]>}>
      : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }

  // The default [2, 4] grid gives sg_data [32, 16], which [8, 32] does not
  // divide, so the [4, 2] grid is chosen instead.
  // CHECK-LABEL: gpu.func @load_wide_inst_data_no_consumer
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 32]>}>
  gpu.func @load_wide_inst_data_no_consumer(%src: memref<64x64xf16>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    gpu.return
  }

  // CHECK-LABEL: gpu.func @load_inst_data_no_consumer
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [32, 16], inst_data = [16, 16]>}>
  gpu.func @load_inst_data_no_consumer(%src: memref<64x64xf16>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [16, 16]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    gpu.return
  }
}

// -----

// Dims 1 and 2, with sg_layout 1, sit between the split dims 3 and 4 in the
// order. Only dim 3 is distributed, so the group collapses, and the order
// [4, 1, 2, 3, 0] becomes [1, 2, 3, 0].
gpu.module @test {
  // CHECK-LABEL: shape_cast_split_unit_dims_between_in_order
  gpu.func @shape_cast_split_unit_dims_between_in_order(%src: memref<2x1x32x16xf16>, %dst: memref<2x1x32x4x4xf16>) kernel {
    // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 1, 1, 2], sg_data = [1, 1, 32, 8], order = [1, 2, 3, 0]>}>
    // CHECK: vector.shape_cast {{.*}} {layout_result_0 = #xegpu.layout<sg_layout = [2, 1, 1, 2, 1], sg_data = [1, 1, 32, 2, 4], order = [4, 1, 2, 3, 0]>}
    %src_desc = xegpu.create_nd_tdesc %src : memref<2x1x32x16xf16> -> !xegpu.tensor_desc<2x1x32x16xf16>
    %data = xegpu.load_nd %src_desc[0, 0, 0, 0] : !xegpu.tensor_desc<2x1x32x16xf16> -> vector<2x1x32x16xf16>
    %cast = vector.shape_cast %data : vector<2x1x32x16xf16> to vector<2x1x32x4x4xf16>
    %dst_desc = xegpu.create_nd_tdesc %dst : memref<2x1x32x4x4xf16> -> !xegpu.tensor_desc<2x1x32x4x4xf16>
    xegpu.store_nd %cast, %dst_desc[0, 0, 0, 0, 0] <{layout = #xegpu.layout<sg_layout = [2, 1, 1, 2, 1], sg_data = [1, 1, 32, 2, 4], order = [4, 1, 2, 3, 0]>}> : vector<2x1x32x4x4xf16>, !xegpu.tensor_desc<2x1x32x4x4xf16>
    gpu.return
  }
}

// -----

// `order` lists dims from the fastest. The consumer walks dims 1, 2, 0; the
// reduction dim 3 goes right inside its outer neighbor dim 2, so slicing it
// off gives back the consumer's order.
gpu.module @test {
  // CHECK-LABEL: reduction_consumer_order_not_self_inverse
  gpu.func @reduction_consumer_order_not_self_inverse(%src: memref<8x16x32x64xf32>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    // CHECK: vector.multi_reduction <add>, {{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [2, 2, 2, 1], sg_data = [4, 8, 16, 64], order = [1, 3, 2, 0]>, dims = [3]>} [3]
    %d = xegpu.create_nd_tdesc %src : memref<8x16x32x64xf32> -> !xegpu.tensor_desc<8x16x32x64xf32>
    %x = xegpu.load_nd %d[0, 0, 0, 0] : !xegpu.tensor_desc<8x16x32x64xf32> -> vector<8x16x32x64xf32>
    %acc = arith.constant dense<0.0> : vector<8x16x32xf32>
    %r = vector.multi_reduction <add>, %x, %acc [3] : vector<8x16x32x64xf32> to vector<8x16x32xf32>
    %c = xegpu.convert_layout %r <{target_layout = #xegpu.layout<sg_layout = [2, 2, 2], sg_data = [4, 8, 16], order = [1, 2, 0]>}> : vector<8x16x32xf32>
    "test.use"(%c) : (vector<8x16x32xf32>) -> ()
    gpu.return
  }
}

// -----

// Reduction dims before the first retained dim go right outside their inner
// neighbor: dims 1 and 0 follow dim 2 in the walk.
gpu.module @test {
  // CHECK-LABEL: reduction_leading_dims_consumer_order
  gpu.func @reduction_leading_dims_consumer_order(%src: memref<8x16x32x64xf32>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    // CHECK: vector.multi_reduction <add>, {{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<sg_layout = [1, 1, 2, 4], sg_data = [8, 16, 16, 16], order = [2, 1, 0, 3]>, dims = [0, 1]>} [0, 1]
    %d = xegpu.create_nd_tdesc %src : memref<8x16x32x64xf32> -> !xegpu.tensor_desc<8x16x32x64xf32>
    %x = xegpu.load_nd %d[0, 0, 0, 0] : !xegpu.tensor_desc<8x16x32x64xf32> -> vector<8x16x32x64xf32>
    %acc = arith.constant dense<0.0> : vector<32x64xf32>
    %r = vector.multi_reduction <add>, %x, %acc [0, 1] : vector<8x16x32x64xf32> to vector<32x64xf32>
    %c = xegpu.convert_layout %r <{target_layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16], order = [0, 1]>}> : vector<32x64xf32>
    "test.use"(%c) : (vector<32x64xf32>) -> ()
    gpu.return
  }
}

// -----

// A store_nd that specifies only inst_data keeps it on a grid chosen to fit it.
// A load_nd with the same inst_data then follows the store's grid.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_store_same_inst_data
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 32]>}>
  // CHECK-NOT: xegpu.convert_layout
  // CHECK: xegpu.store_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 32]>}>
  gpu.func @load_store_same_inst_data(%src: memref<64x64xi8>, %dst: memref<64x64xi8>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xi8> -> !xegpu.tensor_desc<64x64xi8>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xi8> -> !xegpu.tensor_desc<64x64xi8>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32]>}>
      : !xegpu.tensor_desc<64x64xi8> -> vector<64x64xi8>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32]>}>
      : vector<64x64xi8>, !xegpu.tensor_desc<64x64xi8>
    gpu.return
  }
}

// -----

// A prefetch_nd that specifies only inst_data keeps it on a grid chosen to fit
// it.
gpu.module @test {
  // CHECK-LABEL: gpu.func @prefetch_inst_data
  // CHECK: xegpu.prefetch_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 32]>}>
  gpu.func @prefetch_inst_data(%src: memref<64x64xi8>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xi8> -> !xegpu.tensor_desc<64x64xi8>
    xegpu.prefetch_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32]>}> : !xegpu.tensor_desc<64x64xi8>
    gpu.return
  }
}

// -----

// The loads of A and B follow the dpas grid, which broadcasts K: 16 subgroups
// share the four [32, 32] blocks of each, so inst_data need not fit an even
// split of the data.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_inst_data_dpas_broadcast_k
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32], inst_data = [32, 32]>}> {{.*}} -> vector<128x32xf16>
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32], inst_data = [32, 32]>}> {{.*}} -> vector<32x128xf16>
  gpu.func @load_inst_data_dpas_broadcast_k(%a: memref<128x32xf16>, %b: memref<32x128xf16>, %c: memref<128x128xf32>) kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %ad = xegpu.create_nd_tdesc %a : memref<128x32xf16> -> !xegpu.tensor_desc<128x32xf16>
    %bd = xegpu.create_nd_tdesc %b : memref<32x128xf16> -> !xegpu.tensor_desc<32x128xf16>
    %cd = xegpu.create_nd_tdesc %c : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32>
    %av = xegpu.load_nd %ad[0, 0] <{layout = #xegpu.layout<inst_data = [32, 32]>}>
      : !xegpu.tensor_desc<128x32xf16> -> vector<128x32xf16>
    %bv = xegpu.load_nd %bd[0, 0] <{layout = #xegpu.layout<inst_data = [32, 32]>}>
      : !xegpu.tensor_desc<32x128xf16> -> vector<32x128xf16>
    %d = xegpu.dpas %av, %bv <{layout_cd = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32]>}>
      : vector<128x32xf16>, vector<32x128xf16> -> vector<128x128xf32>
    xegpu.store_nd %d, %cd[0, 0] <{layout = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32]>}>
      : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32>
    gpu.return
  }
}

// -----

// A user order equal to the consumer's, here its default [1, 0], is accepted.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_order_same_as_consumer
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64], inst_data = [8, 16], lane_layout = [2, 8], lane_data = [1, 1]>}>
  gpu.func @load_order_same_as_consumer(%src: memref<64x64xf16>, %dst: memref<64x64xf16>) kernel {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [2, 8], lane_data = [1, 1], order = [1, 0]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64]>}>
      : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}

// -----

// The user's order applies to the lanes. For [1, 16] lanes, [0, 1] gives the same
// numbering as the consumer's default [1, 0], so the load is accepted.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_equivalent_lane_order
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [32, 16], inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
  // CHECK-NOT: xegpu.convert_layout
  gpu.func @load_equivalent_lane_order(%src: memref<64x64xf16>, %dst: memref<64x64xf16>) kernel {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1], order = [0, 1]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [32, 16]>}>
      : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}

// -----

// The consumer's lane fields are for its own inst_data, so a load_nd with
// another inst_data does not take them.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_inst_data_drops_consumer_lanes
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 32]>}>
  gpu.func @load_inst_data_drops_consumer_lanes(%src: memref<64x64xf16>, %dst: memref<64x64xf16>) kernel {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
      : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}

// -----

// If the consumer's layout is a slice, the load_nd keeps both the slice and the
// user's inst_data; the sliced dim gets a unit inst_data.
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_inst_data_sliced_consumer
  // CHECK: xegpu.load_nd
  // CHECK-SAME: layout = #xegpu.slice<#xegpu.layout<sg_layout = [1, 1, 4, 1], sg_data = [64, 1, 1, 64], inst_data = [1, 1, 1, 16], order = [3, 1, 0, 2]>, dims = [0]>
  gpu.func @load_inst_data_sliced_consumer(%metadata: memref<1x1x64xf16>, %output: memref<64x64xf16>) kernel attributes {intel_reqd_sub_group_size = 16 : i32, known_block_size = array<i32: 64, 1, 1>} {
    %desc = xegpu.create_nd_tdesc %metadata : memref<1x1x64xf16> -> !xegpu.tensor_desc<1x1x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %loaded = xegpu.load_nd %desc[0, 0, 0] <{layout = #xegpu.layout<inst_data = [1, 1, 16]>}> : !xegpu.tensor_desc<1x1x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<1x1x64xf16>
    %transposed = vector.transpose %loaded, [0, 2, 1] : vector<1x1x64xf16> to vector<1x64x1xf16>
    %broadcast = vector.broadcast %transposed : vector<1x64x1xf16> to vector<64x1x64x1xf16>
    %permuted = vector.transpose %broadcast, [1, 2, 3, 0] : vector<64x1x64x1xf16> to vector<1x64x1x64xf16>
    %tile = vector.shape_cast %permuted : vector<1x64x1x64xf16> to vector<64x64xf16>
    %out_desc = xegpu.create_nd_tdesc %output : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    xegpu.store_nd %tile, %out_desc[0, 0] <{layout = #xegpu.layout<sg_layout = [1, 4], sg_data = [64, 64], order = [0, 1]>}> : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}
