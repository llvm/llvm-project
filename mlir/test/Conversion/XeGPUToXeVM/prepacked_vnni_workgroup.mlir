// RUN: mlir-opt %s --gpu-lower-to-xevm-pipeline='xegpu-op-level=workgroup zebin-chip=cri binary-format=skip' | FileCheck %s --implicit-check-not='vector<32xi32>' --implicit-check-not='vector<64xbf16>'

#a = #xegpu.layout<sg_layout = [1, 2], sg_data = [8, 32], inst_data = [8, 16]>
#b_load = #xegpu.layout<sg_layout = [1, 2], sg_data = [32, 32], inst_data = [32, 32]>
#b_mma = #xegpu.layout<sg_layout = [1, 2], sg_data = [32, 32], inst_data = [16, 16]>
#c = #xegpu.layout<sg_layout = [1, 2], sg_data = [8, 32], inst_data = [8, 16]>
!b_desc = !xegpu.tensor_desc<32x64xbf16, #b_load, #xegpu.block_tdesc_attr<prepacked_vnni = true>>

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // CHECK-LABEL: llvm.func spir_kernelcc @gemm
    // CHECK: llvm.call {{.*}}intel_sub_group_2d_block_read_32b_32r16x1c
    // CHECK-COUNT-4: llvm.load {{.*}} : !llvm.ptr -> vector<8xi32>
    // CHECK: llvm.call {{.*}}intel_sub_group_bf16_bf16_matrix_mad_k16
    gpu.func @gemm(%a: memref<8x32xbf16>, %b: memref<32x64xbf16>, %c: memref<8x64xf32>) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
      %ad = xegpu.create_nd_tdesc %a : memref<8x32xbf16> -> !xegpu.tensor_desc<8x32xbf16, #a>
      %bd = xegpu.create_nd_tdesc %b : memref<32x64xbf16> -> !b_desc
      %cd = xegpu.create_nd_tdesc %c : memref<8x64xf32> -> !xegpu.tensor_desc<8x64xf32, #c>
      %lhs = xegpu.load_nd %ad[0, 0] <{layout = #a}> : !xegpu.tensor_desc<8x32xbf16, #a> -> vector<8x32xbf16>
      %rhs = xegpu.load_nd %bd[0, 0] <{layout = #b_load}> : !b_desc -> vector<32x64xbf16>
      %zero = arith.constant dense<0.0> : vector<8x64xf32>
      %acc = xegpu.dpas %lhs, %rhs, %zero <{layout_a = #a, layout_b = #b_mma, layout_cd = #c}> : vector<8x32xbf16>, vector<32x64xbf16>, vector<8x64xf32> -> vector<8x64xf32>
      xegpu.store_nd %acc, %cd[0, 0] <{layout = #c}> : vector<8x64xf32>, !xegpu.tensor_desc<8x64xf32, #c>
      gpu.return
    }
  }
}
