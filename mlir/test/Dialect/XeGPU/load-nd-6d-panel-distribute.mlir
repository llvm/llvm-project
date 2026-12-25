// RUN: mlir-opt %s -xegpu-wg-to-sg-distribute -xegpu-blocking -xegpu-sg-to-lane-distribute -canonicalize | FileCheck %s

// Verify 5D/6D panel-stacked VNNI loads directly out of 6D memrefs distribute
// from workgroup -> subgroup -> blocking -> lane without falsely setting packed
// or transpose on the lane-level load_nd.

#bf16_layout = #xegpu.layout<sg_layout = [1, 1, 2, 1, 1], sg_data = [2, 16, 1, 16, 2], inst_data = [2, 16, 1, 16, 2], lane_layout = [1, 1, 1, 16, 1], lane_data = [1, 1, 1, 1, 2]>
#fp8_layout  = #xegpu.layout<sg_layout = [1, 1, 1, 2, 1, 1], sg_data = [1, 4, 8, 1, 16, 4], inst_data = [1, 4, 8, 1, 16, 4], lane_layout = [1, 1, 1, 1, 16, 1], lane_data = [1, 1, 1, 1, 1, 4]>
#fp4_layout  = #xegpu.layout<sg_layout = [1, 1, 1, 2, 1, 1], sg_data = [1, 4, 8, 1, 16, 8], inst_data = [1, 4, 8, 1, 16, 8], lane_layout = [1, 1, 1, 1, 16, 1], lane_data = [1, 1, 1, 1, 1, 8]>

gpu.module @test [#xevm.target<chip = "cri">] {
  // CHECK-LABEL: gpu.func @distribute_bf16_5d_of_6d
  // CHECK: %[[TD:.*]] = xegpu.create_nd_tdesc %arg0 : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x16x1x16x2xbf16>
  // CHECK: xegpu.load_nd %[[TD]][0, %c0, %c0, %{{.*}}, %c0, %c0] : !xegpu.tensor_desc<2x16x1x16x2xbf16> -> vector<64xbf16>
  // CHECK-NOT: packed
  // CHECK-NOT: transpose
  gpu.func @distribute_bf16_5d_of_6d(%src: memref<3x2x16x4x16x2xbf16>, %dst: memref<3x2x16x4x16x2xbf16>) {
    %td = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x16x2x16x2xbf16, #bf16_layout>
    %dst_td = xegpu.create_nd_tdesc %dst : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x16x2x16x2xbf16, #bf16_layout>
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0, 0] <{layout = #bf16_layout}> : !xegpu.tensor_desc<2x16x2x16x2xbf16, #bf16_layout> -> vector<2x16x2x16x2xbf16>
    xegpu.store_nd %v, %dst_td[0, 0, 0, 0, 0] <{layout = #bf16_layout}> : vector<2x16x2x16x2xbf16>, !xegpu.tensor_desc<2x16x2x16x2xbf16, #bf16_layout>
    gpu.return
  }

  // CHECK-LABEL: gpu.func @distribute_fp8_6d
  // CHECK: %[[TD:.*]] = xegpu.create_nd_tdesc %arg0 : memref<3x4x8x2x16x4xf8E5M2> -> !xegpu.tensor_desc<1x4x8x1x16x4xf8E5M2>
  // CHECK: xegpu.load_nd %[[TD]][%c0, %c0, %c0, %{{.*}}, %c0, %c0] : !xegpu.tensor_desc<1x4x8x1x16x4xf8E5M2> -> vector<128xf8E5M2>
  // CHECK-NOT: packed
  // CHECK-NOT: transpose
  gpu.func @distribute_fp8_6d(%src: memref<3x4x8x2x16x4xf8E5M2>, %dst: memref<3x4x8x2x16x4xf8E5M2>) {
    %td = xegpu.create_nd_tdesc %src : memref<3x4x8x2x16x4xf8E5M2> -> !xegpu.tensor_desc<1x4x8x2x16x4xf8E5M2, #fp8_layout>
    %dst_td = xegpu.create_nd_tdesc %dst : memref<3x4x8x2x16x4xf8E5M2> -> !xegpu.tensor_desc<1x4x8x2x16x4xf8E5M2, #fp8_layout>
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0, 0] <{layout = #fp8_layout}> : !xegpu.tensor_desc<1x4x8x2x16x4xf8E5M2, #fp8_layout> -> vector<1x4x8x2x16x4xf8E5M2>
    xegpu.store_nd %v, %dst_td[0, 0, 0, 0, 0, 0] <{layout = #fp8_layout}> : vector<1x4x8x2x16x4xf8E5M2>, !xegpu.tensor_desc<1x4x8x2x16x4xf8E5M2, #fp8_layout>
    gpu.return
  }

  // CHECK-LABEL: gpu.func @distribute_fp4_6d
  // CHECK: %[[TD:.*]] = xegpu.create_nd_tdesc %arg0 : memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>> -> !xegpu.tensor_desc<1x4x8x1x16x8xf4E2M1FN>
  // CHECK: xegpu.load_nd %[[TD]][%c0, %c0, %c0, %{{.*}}, %c0, %c0] : !xegpu.tensor_desc<1x4x8x1x16x8xf4E2M1FN> -> vector<256xf4E2M1FN>
  // CHECK-NOT: packed
  // CHECK-NOT: transpose
  gpu.func @distribute_fp4_6d(%src: memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>>, %dst: memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>>) {
    %td = xegpu.create_nd_tdesc %src : memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>> -> !xegpu.tensor_desc<1x4x8x2x16x8xf4E2M1FN, #fp4_layout>
    %dst_td = xegpu.create_nd_tdesc %dst : memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>> -> !xegpu.tensor_desc<1x4x8x2x16x8xf4E2M1FN, #fp4_layout>
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0, 0] <{layout = #fp4_layout}> : !xegpu.tensor_desc<1x4x8x2x16x8xf4E2M1FN, #fp4_layout> -> vector<1x4x8x2x16x8xf4E2M1FN>
    xegpu.store_nd %v, %dst_td[0, 0, 0, 0, 0, 0] <{layout = #fp4_layout}> : vector<1x4x8x2x16x8xf4E2M1FN>, !xegpu.tensor_desc<1x4x8x2x16x8xf4E2M1FN, #fp4_layout>
    gpu.return
  }
}
