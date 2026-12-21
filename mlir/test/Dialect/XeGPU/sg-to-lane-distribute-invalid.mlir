// RUN: mlir-opt --xevm-attach-target='module=xevm_* chip=cri' \
// RUN: --test-xegpu-sg-to-lane-distribute --split-input-file \
// RUN: --verify-diagnostics %s

gpu.module @xevm_module {
// A fourfold shrink needs the SLM fallback, which requires known_block_size.
gpu.func @convert_layout_quarter_shrink_no_block_size() {
  %scale_a_src = arith.constant dense<1.0> : vector<16x4xf8E8M0FNU>
  // expected-error @+1 {{failed to legalize operation 'xegpu.convert_layout'}}
  %cvt = xegpu.convert_layout %scale_a_src
    <{
      input_layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1]>,
      target_layout = #xegpu.layout<lane_layout = [4, 1], lane_data = [1, 1]>
    }> : vector<16x4xf8E8M0FNU>
  gpu.return
}
}
