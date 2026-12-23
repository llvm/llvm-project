// RUN: mlir-opt %s -split-input-file -convert-xegpu-to-xevm -canonicalize | FileCheck %s

// Plain 64-byte-wide 2D block loads (array_length = 1, no pack/transpose)
// widen to 32-bit block loads (elem_size_in_bits = 32, tile_width = 16):
//   bf16: tileW = 32 -> 16 dwords
//   fp8:  tileW = 64 -> 16 dwords
//   fp4:  tileW = 128 -> 16 dwords

gpu.module @test {
  // CHECK-LABEL: gpu.func @widen_bf16
  gpu.func @widen_bf16(%src: memref<96x128xbf16>) -> vector<64xbf16> {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 256 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 96 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 32 : i32
    // CHECK-DAG: %[[Y:.*]] = arith.constant 64 : i32
    %td = xegpu.create_nd_tdesc %src : memref<96x128xbf16> -> !xegpu.tensor_desc<32x32xbf16>
    // CHECK: %[[V:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[V]] : vector<32xi32> to vector<64xbf16>
    %v = xegpu.load_nd %td[64, 64] : !xegpu.tensor_desc<32x32xbf16> -> vector<64xbf16>
    gpu.return %v : vector<64xbf16>
  }

  // CHECK-LABEL: gpu.func @widen_fp8
  gpu.func @widen_fp8(%src: memref<96x128xf8E5M2>) -> vector<128xf8E5M2> {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 128 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 96 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[Y:.*]] = arith.constant 64 : i32
    %td = xegpu.create_nd_tdesc %src : memref<96x128xf8E5M2> -> !xegpu.tensor_desc<32x64xf8E5M2>
    // CHECK: %[[V:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[WIDTH]], %[[X]], %[[Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[V]] : vector<32xi32> to vector<128xf8E5M2>
    %v = xegpu.load_nd %td[64, 64] : !xegpu.tensor_desc<32x64xf8E5M2> -> vector<128xf8E5M2>
    gpu.return %v : vector<128xf8E5M2>
  }

  // CHECK-LABEL: gpu.func @widen_fp4
  gpu.func @widen_fp4(%src: memref<64x256xf4E2M1FN, strided<[320, 1]>>) -> vector<256xf4E2M1FN> {
    // CHECK-DAG: %[[WIDTH:.*]] = arith.constant 128 : i32
    // CHECK-DAG: %[[PITCH:.*]] = arith.constant 160 : i32
    // CHECK-DAG: %[[HEIGHT:.*]] = arith.constant 64 : i32
    // CHECK-DAG: %[[X:.*]] = arith.constant 16 : i32
    // CHECK-DAG: %[[Y:.*]] = arith.constant 32 : i32
    %td = xegpu.create_nd_tdesc %src : memref<64x256xf4E2M1FN, strided<[320, 1]>> -> !xegpu.tensor_desc<32x128xf4E2M1FN>
    // CHECK: %[[V:.*]] = xevm.blockload2d %{{.*}}, %[[WIDTH]], %[[HEIGHT]], %[[PITCH]], %[[X]], %[[Y]]
    // CHECK-SAME: elem_size_in_bits = 32 : i32, pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false, v_blocks = 1 : i32
    // CHECK-SAME: -> vector<32xi32>
    // CHECK: vector.bitcast %[[V]] : vector<32xi32> to vector<256xf4E2M1FN>
    %v = xegpu.load_nd %td[32, 128] : !xegpu.tensor_desc<32x128xf4E2M1FN> -> vector<256xf4E2M1FN>
    gpu.return %v : vector<256xf4E2M1FN>
  }
}
