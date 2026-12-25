// RUN: mlir-opt %s -split-input-file -convert-xegpu-to-xevm -verify-diagnostics

gpu.module @test {
  gpu.func @nonzero_pack_offset(%src: memref<3x2x16x4x16x2xbf16>) -> vector<64xbf16> {
    %td = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x16x1x16x2xbf16>
    // expected-error @+1 {{failed to legalize operation 'xegpu.load_nd'}}
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0, 1] : !xegpu.tensor_desc<2x16x1x16x2xbf16> -> vector<64xbf16>
    gpu.return %v : vector<64xbf16>
  }
}

// -----

gpu.module @test {
  // Multi-band tile with partial k_dw (8 != 16) is not contiguous in memory.
  gpu.func @noncontiguous_multi_band(%src: memref<3x2x16x4x16x2xbf16>) -> vector<32xbf16> {
    // expected-error @+1 {{failed to legalize operation 'xegpu.create_nd_tdesc'}}
    %td = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x8x1x16x2xbf16>
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0, 0] : !xegpu.tensor_desc<2x8x1x16x2xbf16> -> vector<32xbf16>
    gpu.return %v : vector<32xbf16>
  }
}

// -----

gpu.module @test {
  // Stride of dim 4 (4) != pack factor (2), so inner X dims are not contiguous.
  gpu.func @noncontiguous_inner_x(%src: memref<3x2x16x4x16x2xbf16, strided<[8192, 4096, 256, 64, 4, 1]>>) -> vector<64xbf16> {
    // expected-error @+1 {{failed to legalize operation 'xegpu.create_nd_tdesc'}}
    %td = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16, strided<[8192, 4096, 256, 64, 4, 1]>> -> !xegpu.tensor_desc<2x16x1x16x2xbf16>
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0, 0] : !xegpu.tensor_desc<2x16x1x16x2xbf16> -> vector<64xbf16>
    gpu.return %v : vector<64xbf16>
  }
}

// -----

gpu.module @test {
  // 5 offsets on a 5D descriptor from a 6D source is missing the K-panel offset.
  gpu.func @missing_k_panel_offset(%src: memref<3x2x16x4x16x2xbf16>) -> vector<64xbf16> {
    %td = xegpu.create_nd_tdesc %src : memref<3x2x16x4x16x2xbf16> -> !xegpu.tensor_desc<2x16x1x16x2xbf16>
    // expected-error @+1 {{failed to legalize operation 'xegpu.load_nd'}}
    %v = xegpu.load_nd %td[0, 0, 0, 0, 0] : !xegpu.tensor_desc<2x16x1x16x2xbf16> -> vector<64xbf16>
    gpu.return %v : vector<64xbf16>
  }
}
