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
