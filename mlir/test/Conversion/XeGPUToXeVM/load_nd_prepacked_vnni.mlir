// RUN: mlir-opt %s -convert-xegpu-to-xevm -canonicalize | FileCheck %s

gpu.module @test {
  // CHECK-LABEL: gpu.func @prepacked_bf16
  gpu.func @prepacked_bf16(%src: memref<96x128xbf16>) -> (vector<64xbf16>, vector<16xbf16>) {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 256 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 96 : i32
    // CHECK-DAG: %[[PANEL_X:.*]] = arith.constant 32 : i32
    // CHECK-DAG: %[[PANEL_Y:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[HALF_X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[HALF_Y:.*]] = arith.constant 56 : i32
    %panel = xegpu.create_nd_tdesc %src : memref<96x128xbf16> -> !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
    %half = xegpu.create_nd_tdesc %src : memref<96x128xbf16> -> !xegpu.tensor_desc<16x16xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>

    // CHECK: %[[PANEL:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[PANEL_X]], %[[PANEL_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[PANEL]] : vector<32xi32> to vector<64xbf16>
    %p = xegpu.load_nd %panel[64, 64] : !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>> -> vector<64xbf16>

    // CHECK: %[[HALF:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[HALF_X]], %[[HALF_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 8 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<8xi32>
    // CHECK: vector.bitcast %[[HALF]] : vector<8xi32> to vector<16xbf16>
    %h = xegpu.load_nd %half[48, 48] : !xegpu.tensor_desc<16x16xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>> -> vector<16xbf16>
    gpu.return %p, %h : vector<64xbf16>, vector<16xbf16>
  }

  // CHECK-LABEL: gpu.func @prepacked_fp8
  gpu.func @prepacked_fp8(%src: memref<96x128xf8E5M2>) -> (vector<128xf8E5M2>, vector<16xf8E5M2>) {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 128 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 96 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[PANEL_Y:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[SLICE_Y:.*]] = arith.constant 60 : i32
    %panel = xegpu.create_nd_tdesc %src : memref<96x128xf8E5M2> -> !xegpu.tensor_desc<32x16xf8E5M2, #xegpu.block_tdesc_attr<array_length = 4, prepacked_vnni = true>>
    %slice = xegpu.create_nd_tdesc %src : memref<96x128xf8E5M2> -> !xegpu.tensor_desc<16x16xf8E5M2, #xegpu.block_tdesc_attr<prepacked_vnni = true>>

    // CHECK: %[[PANEL:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[PANEL_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[PANEL]] : vector<32xi32> to vector<128xf8E5M2>
    %p = xegpu.load_nd %panel[64, 64] : !xegpu.tensor_desc<32x16xf8E5M2, #xegpu.block_tdesc_attr<array_length = 4, prepacked_vnni = true>> -> vector<128xf8E5M2>

    // The fourth N16 band starts at physical row 56, then K=48 adds four rows.
    // CHECK: %[[SLICE:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[SLICE_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 4 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<4xi32>
    // CHECK: vector.bitcast %[[SLICE]] : vector<4xi32> to vector<16xf8E5M2>
    %s = xegpu.load_nd %slice[48, 112] : !xegpu.tensor_desc<16x16xf8E5M2, #xegpu.block_tdesc_attr<prepacked_vnni = true>> -> vector<16xf8E5M2>
    gpu.return %p, %s : vector<128xf8E5M2>, vector<16xf8E5M2>
  }

  // CHECK-LABEL: gpu.func @prepacked_fp8_band_pair
  gpu.func @prepacked_fp8_band_pair(%src: memref<32x64xf8E4M3FN>) -> vector<64xf8E4M3FN> {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 32 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 0 : i32
    // CHECK-DAG: %[[Y:.*]] = arith.constant 16 : i32
    %desc = xegpu.create_nd_tdesc %src : memref<32x64xf8E4M3FN> -> !xegpu.tensor_desc<32x16xf8E4M3FN, #xegpu.block_tdesc_attr<array_length = 2, prepacked_vnni = true>>
    // The second pair of bands occupies physical rows 16 through 31.
    // CHECK: %[[BANDS:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 16 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<16xi32>
    // CHECK: vector.bitcast %[[BANDS]] : vector<16xi32> to vector<64xf8E4M3FN>
    %v = xegpu.load_nd %desc[0, 32] : !xegpu.tensor_desc<32x16xf8E4M3FN, #xegpu.block_tdesc_attr<array_length = 2, prepacked_vnni = true>> -> vector<64xf8E4M3FN>
    gpu.return %v : vector<64xf8E4M3FN>
  }

  // CHECK-LABEL: gpu.func @prepacked_fp4
  gpu.func @prepacked_fp4(%src: memref<128x128xf4E2M1FN, strided<[160, 1]>>) -> (vector<256xf4E2M1FN>, vector<16xf4E2M1FN>) {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 128 : i32
    // CHECK-DAG: %[[PITCH:.*]] = arith.constant 160 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[PANEL_Y:.*]] = arith.constant 32 : i32
    // CHECK-DAG: %[[SLICE_Y:.*]] = arith.constant 58 : i32
    %panel = xegpu.create_nd_tdesc %src : memref<128x128xf4E2M1FN, strided<[160, 1]>> -> !xegpu.tensor_desc<64x16xf4E2M1FN, #xegpu.block_tdesc_attr<array_length = 4, prepacked_vnni = true>>
    %slice = xegpu.create_nd_tdesc %src : memref<128x128xf4E2M1FN, strided<[160, 1]>> -> !xegpu.tensor_desc<16x16xf4E2M1FN, #xegpu.block_tdesc_attr<prepacked_vnni = true>>

    // CHECK: %[[PANEL:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[PITCH]], %[[X]], %[[PANEL_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[PANEL]] : vector<32xi32> to vector<256xf4E2M1FN>
    %p = xegpu.load_nd %panel[64, 64] : !xegpu.tensor_desc<64x16xf4E2M1FN, #xegpu.block_tdesc_attr<array_length = 4, prepacked_vnni = true>> -> vector<256xf4E2M1FN>

    // K64 maps to Y32; the fourth N16 band adds 24 rows, and K80 adds two.
    // CHECK: %[[SLICE:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[PITCH]], %[[X]], %[[SLICE_Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 2 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<2xi32>
    // CHECK: vector.bitcast %[[SLICE]] : vector<2xi32> to vector<16xf4E2M1FN>
    %s = xegpu.load_nd %slice[80, 112] : !xegpu.tensor_desc<16x16xf4E2M1FN, #xegpu.block_tdesc_attr<prepacked_vnni = true>> -> vector<16xf4E2M1FN>
    gpu.return %p, %s : vector<256xf4E2M1FN>, vector<16xf4E2M1FN>
  }
}
