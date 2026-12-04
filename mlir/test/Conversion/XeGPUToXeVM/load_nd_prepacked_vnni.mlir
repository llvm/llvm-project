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
}
