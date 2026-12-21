// RUN: mlir-opt %s --convert-gpu-to-rocdl='arch=amdgpu9.42-amd-amdhsa index-bitwidth=32' -verify-diagnostics

// With 32-bit indices, the converted `index` elements are narrower than the
// memref elements, so the element offsets would be wrong.
gpu.module @test_module {
  gpu.func @cmpswap_index_vector(%src : vector<2xindex>, %cmp : vector<2xindex>, %buf : memref<64xindex>, %idx : i32) {
    // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap does not support 'vector<2xindex>'}}
    %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<2xindex> -> memref<64xindex>, i32
    gpu.return
  }
}
