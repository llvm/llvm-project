// RUN: mlir-opt %s -convert-xegpu-to-xevm -canonicalize | FileCheck %s

// Lower 5D and 6D panel-stacked VNNI loads directly out of 6D strided memrefs
// [K/panelH, bands, panelH/pack, N/panelW, 16, pack] to 32-bit blockload2d ops
// without any XeGPU storage-layout attributes.

gpu.module @test {
  // Logical 96x128 bf16: [K/32=3, 2n, 16k, N/32=4, 16n, 2k].
  // CHECK-LABEL: gpu.func @panel_6d_bf16
  gpu.func @panel_6d_bf16(%src: memref<3x2x16x4x16x2xbf16>) -> (vector<64xbf16>, vector<16xbf16>) {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 256 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 96 : i32
    // CHECK-DAG: %[[PANEL_X:.*]] = arith.constant 32 : i32
    // CHECK-DAG: %[[PANEL_Y:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[HALF_X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[HALF_Y:.*]] = arith.constant 56 : i32
    %panel = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x16x1x16x2xbf16>
    %half = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<1x8x1x16x2xbf16>

    // CHECK: %[[PANEL:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[PANEL_X]], %[[PANEL_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[PANEL]] : vector<32xi32> to vector<64xbf16>
    %p = xegpu.load_nd %panel[2, 0, 0, 2, 0, 0] : !xegpu.tensor_desc<2x16x1x16x2xbf16> -> vector<64xbf16>

    // CHECK: %[[HALF:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[HALF_X]], %[[HALF_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 8 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<8xi32>
    // CHECK: vector.bitcast %[[HALF]] : vector<8xi32> to vector<16xbf16>
    %h = xegpu.load_nd %half[1, 1, 8, 1, 0, 0] : !xegpu.tensor_desc<1x8x1x16x2xbf16> -> vector<16xbf16>
    gpu.return %p, %h : vector<64xbf16>, vector<16xbf16>
  }

  // Logical 96x128 f8E5M2: [K/32=3, 4n, 8k, N/64=2, 16n, 4k].
  // CHECK-LABEL: gpu.func @panel_6d_fp8
  gpu.func @panel_6d_fp8(%src: memref<3x4x8x2x16x4xf8E5M2>) -> (vector<128xf8E5M2>, vector<16xf8E5M2>) {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 128 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 96 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[PANEL_Y:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[SLICE_Y:.*]] = arith.constant 60 : i32
    %panel = xegpu.create_nd_tdesc %src : memref<3x4x8x2x16x4xf8E5M2> -> !xegpu.tensor_desc<1x4x8x1x16x4xf8E5M2>
    %slice = xegpu.create_nd_tdesc %src : memref<3x4x8x2x16x4xf8E5M2> -> !xegpu.tensor_desc<1x1x4x1x16x4xf8E5M2>

    // CHECK: %[[PANEL:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[PANEL_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[PANEL]] : vector<32xi32> to vector<128xf8E5M2>
    %p = xegpu.load_nd %panel[2, 0, 0, 1, 0, 0] : !xegpu.tensor_desc<1x4x8x1x16x4xf8E5M2> -> vector<128xf8E5M2>

    // CHECK: %[[SLICE:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[SLICE_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 4 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<4xi32>
    // CHECK: vector.bitcast %[[SLICE]] : vector<4xi32> to vector<16xf8E5M2>
    %s = xegpu.load_nd %slice[1, 3, 4, 1, 0, 0] : !xegpu.tensor_desc<1x1x4x1x16x4xf8E5M2> -> vector<16xf8E5M2>
    gpu.return %p, %s : vector<128xf8E5M2>, vector<16xf8E5M2>
  }

  // Logical 128x128 f4E2M1FN with 160-byte physical pitch:
  // [K/64=2, 4n, 8k, N/64=2, 16n, 8k].
  // CHECK-LABEL: gpu.func @panel_6d_fp4
  gpu.func @panel_6d_fp4(%src: memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>>) -> (vector<256xf4E2M1FN>, vector<16xf4E2M1FN>) {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 128 : i32
    // CHECK-DAG: %[[PITCH:.*]] = arith.constant 160 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[PANEL_Y:.*]] = arith.constant 32 : i32
    // CHECK-DAG: %[[SLICE_Y:.*]] = arith.constant 58 : i32
    %panel = xegpu.create_nd_tdesc %src : memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>> -> !xegpu.tensor_desc<1x4x8x1x16x8xf4E2M1FN>
    %slice = xegpu.create_nd_tdesc %src : memref<2x4x8x2x16x8xf4E2M1FN, strided<[10240, 2560, 320, 128, 8, 1]>> -> !xegpu.tensor_desc<1x1x2x1x16x8xf4E2M1FN>

    // CHECK: %[[PANEL:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[PITCH]], %[[X]], %[[PANEL_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[PANEL]] : vector<32xi32> to vector<256xf4E2M1FN>
    %p = xegpu.load_nd %panel[1, 0, 0, 1, 0, 0] : !xegpu.tensor_desc<1x4x8x1x16x8xf4E2M1FN> -> vector<256xf4E2M1FN>

    // CHECK: %[[SLICE:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[PITCH]], %[[X]], %[[SLICE_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 2 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<2xi32>
    // CHECK: vector.bitcast %[[SLICE]] : vector<2xi32> to vector<16xf4E2M1FN>
    %s = xegpu.load_nd %slice[1, 3, 2, 1, 0, 0] : !xegpu.tensor_desc<1x1x2x1x16x8xf4E2M1FN> -> vector<16xf4E2M1FN>
    gpu.return %p, %s : vector<256xf4E2M1FN>, vector<16xf4E2M1FN>
  }
}
