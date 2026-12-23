// RUN: mlir-opt %s -split-input-file -convert-xegpu-to-xevm -verify-diagnostics

gpu.module @test {
  gpu.func @unaligned_bf16_col(%src: memref<96x128xbf16>) -> vector<64xbf16> {
    %td = xegpu.create_nd_tdesc %src : memref<96x128xbf16> -> !xegpu.tensor_desc<32x32xbf16>
    // expected-error @+2 {{32-bit widened block load requires a dword-aligned column offset}}
    // expected-error @+1 {{failed to legalize operation 'xegpu.load_nd'}}
    %v = xegpu.load_nd %td[0, 1] : !xegpu.tensor_desc<32x32xbf16> -> vector<64xbf16>
    gpu.return %v : vector<64xbf16>
  }
}

// -----

gpu.module @test {
  gpu.func @unaligned_fp8_col(%src: memref<96x128xf8E5M2>) -> vector<128xf8E5M2> {
    %td = xegpu.create_nd_tdesc %src : memref<96x128xf8E5M2> -> !xegpu.tensor_desc<32x64xf8E5M2>
    // expected-error @+2 {{32-bit widened block load requires a dword-aligned column offset}}
    // expected-error @+1 {{failed to legalize operation 'xegpu.load_nd'}}
    %v = xegpu.load_nd %td[0, 2] : !xegpu.tensor_desc<32x64xf8E5M2> -> vector<128xf8E5M2>
    gpu.return %v : vector<128xf8E5M2>
  }
}
