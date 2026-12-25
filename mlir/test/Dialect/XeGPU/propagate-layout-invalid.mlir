// RUN: mlir-opt -xevm-attach-target='chip=cri' -test-xegpu-propagate-layouts="layout-kind=lane" -split-input-file -verify-diagnostics %s

// The default DPAS A / B lane layouts pair only with the native C/D lane
// layout, so a dpas that specifies only a non-native layout_cd is rejected.
gpu.module @test {
  gpu.func @dpas_cd_lane_layout_not_native() kernel {
    %a = arith.constant dense<1.0> : vector<16x16xf16>
    %b = arith.constant dense<2.0> : vector<16x16xf16>
    // expected-error@+1 {{Failed to derive DPAS A and B layouts from the specified C/D layout.}}
    %d = xegpu.dpas %a, %b <{layout_cd = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>}>
      : vector<16x16xf16>, vector<16x16xf16> -> vector<16x16xf32>
    gpu.return
  }
}

// -----
// dpas_mx asks for an f4 B with lane_data = [8, 1], one 4-bit element per row
// per lane. A sub-byte load_nd cannot provide that, so propagation fails.
gpu.module @test {
func.func @dpas_mx_fp4(%arg0: memref<8x64xf4E2M1FN>, %arg1: memref<64x16xf4E2M1FN>, %arg2: memref<8x16xbf16>,
    %arg3: memref<8x2xf8E8M0FNU>, %arg4: memref<2x16xf8E8M0FNU>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<8x16xbf16>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x64xf4E2M1FN> -> !xegpu.tensor_desc<8x64xf4E2M1FN>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<64x16xf4E2M1FN> -> !xegpu.tensor_desc<64x16xf4E2M1FN>
  %2 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<8x64xf4E2M1FN> -> vector<8x64xf4E2M1FN>
  // expected-error@+1 {{the consumer layout requires an unsupported load_nd layout: lane_data = 8 on dimension 0, which is not the contiguous dimension 1, is not supported for sub-byte element type 'f4E2M1FN'; use an 8-bit element type instead}}
  %3 = xegpu.load_nd %1[0, 0] : !xegpu.tensor_desc<64x16xf4E2M1FN> -> vector<64x16xf4E2M1FN>
  %4 = xegpu.create_nd_tdesc %arg3 : memref<8x2xf8E8M0FNU> -> !xegpu.tensor_desc<8x2xf8E8M0FNU>
  %5 = xegpu.load_nd %4[0, 0] : !xegpu.tensor_desc<8x2xf8E8M0FNU> -> vector<8x2xf8E8M0FNU>
  %6 = xegpu.create_nd_tdesc %arg4 : memref<2x16xf8E8M0FNU> -> !xegpu.tensor_desc<2x16xf8E8M0FNU>
  %7 = xegpu.load_nd %6[0, 0] : !xegpu.tensor_desc<2x16xf8E8M0FNU> -> vector<2x16xf8E8M0FNU>
  %8 = xegpu.dpas_mx %2, %3, %cst scale_a = %5 scale_b = %7 : (vector<8x64xf4E2M1FN>, vector<64x16xf4E2M1FN>, vector<8x16xbf16>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<8x16xbf16>
  %9 = xegpu.create_nd_tdesc %arg2 : memref<8x16xbf16> -> !xegpu.tensor_desc<8x16xbf16>
  xegpu.store_nd %8, %9[0, 0] : vector<8x16xbf16>, !xegpu.tensor_desc<8x16xbf16>
  return
}
}
