// RUN: mlir-opt %s -split-input-file --pass-pipeline="builtin.module(xevm-attach-target{chip=cri},gpu.module(xegpu-propagate-layout{layout-kind=subgroup},xegpu-wg-to-sg-distribute,cse,lower-affine,cse,xegpu-propagate-layout{layout-kind=inst},xegpu-blocking))" | FileCheck %s

// layout_cd has both subgroup and instruction fields. Subgroup propagation
// infers the subgroup layouts of A and B, wg-to-sg drops them, and instruction
// propagation infers A [4, 16] and B [16, 16] from the C/D inst_data. Each
// subgroup computes its 8x32 result as four 4x16 tiles, each from two K steps.
// CHECK-LABEL: gpu.func @dpas_cd_stages
// CHECK-NOT: xegpu.dpas
// CHECK: %[[K0_0:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}} <{{.*}} : vector<4x16xf16>, vector<16x16xf16> -> vector<4x16xf32>
// CHECK-NEXT: %[[T0:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}}, %[[K0_0]] <{{.*}} : vector<4x16xf16>, vector<16x16xf16>, vector<4x16xf32> -> vector<4x16xf32>
// CHECK: %[[K0_1:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}} <{{.*}} : vector<4x16xf16>, vector<16x16xf16> -> vector<4x16xf32>
// CHECK-NEXT: %[[T1:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}}, %[[K0_1]] <{{.*}} : vector<4x16xf16>, vector<16x16xf16>, vector<4x16xf32> -> vector<4x16xf32>
// CHECK: %[[K0_2:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}} <{{.*}} : vector<4x16xf16>, vector<16x16xf16> -> vector<4x16xf32>
// CHECK-NEXT: %[[T2:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}}, %[[K0_2]] <{{.*}} : vector<4x16xf16>, vector<16x16xf16>, vector<4x16xf32> -> vector<4x16xf32>
// CHECK: %[[K0_3:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}} <{{.*}} : vector<4x16xf16>, vector<16x16xf16> -> vector<4x16xf32>
// CHECK-NEXT: %[[T3:.*]] = xegpu.dpas %{{[^,]+}}, %{{[^,]+}}, %[[K0_3]] <{{.*}} : vector<4x16xf16>, vector<16x16xf16>, vector<4x16xf32> -> vector<4x16xf32>
// CHECK-NOT: xegpu.dpas
// CHECK: vector.insert_strided_slice %[[T0]], %{{.*}} offsets = [0, 0]
// CHECK: vector.insert_strided_slice %[[T2]], %{{.*}} offsets = [0, 16]
// CHECK: vector.insert_strided_slice %[[T1]], %{{.*}} offsets = [4, 0]
// CHECK: vector.insert_strided_slice %[[T3]], %{{.*}} offsets = [4, 16]
module attributes {gpu.container_module} {
  gpu.module @test {
    gpu.func @dpas_cd_stages(%a: memref<16x32xf16>, %b: memref<32x64xf16>, %out: memref<16x64xf32>) kernel
        attributes {intel_reqd_sub_group_size = 16 : i32, known_block_size = array<i32: 64, 1, 1>} {
      %ad = xegpu.create_nd_tdesc %a : memref<16x32xf16> -> !xegpu.tensor_desc<16x32xf16>
      %bd = xegpu.create_nd_tdesc %b : memref<32x64xf16> -> !xegpu.tensor_desc<32x64xf16>
      %cd = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      %av = xegpu.load_nd %ad[0, 0] : !xegpu.tensor_desc<16x32xf16> -> vector<16x32xf16>
      %bv = xegpu.load_nd %bd[0, 0] : !xegpu.tensor_desc<32x64xf16> -> vector<32x64xf16>
      %d = xegpu.dpas %av, %bv <{layout_cd = #xegpu.layout<sg_layout = [2, 2], sg_data = [8, 32], inst_data = [4, 16]>}>
        : vector<16x32xf16>, vector<32x64xf16> -> vector<16x64xf32>
      xegpu.store_nd %d, %cd[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 2], sg_data = [8, 32]>}>
        : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      gpu.return
    }
  }
}

// -----

// The consumer of the load_nd has a sliced layout with an order. The user's
// inst_data and the slice survive subgroup propagation, and instruction
// propagation completes the inst_data from the slice.
// CHECK-LABEL: gpu.func @load_inst_data_sliced_consumer
// CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<1x1x16xf16>
// CHECK-NOT: xegpu.load_nd
module attributes {gpu.container_module} {
  gpu.module @test {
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
}
