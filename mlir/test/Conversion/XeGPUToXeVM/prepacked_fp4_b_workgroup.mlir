// RUN: mlir-opt %s --gpu-lower-to-xevm-pipeline='xegpu-op-level=workgroup zebin-chip=cri binary-format=skip' | FileCheck %s --implicit-check-not='llvm.call {{.*}}intel_sub_group_2d_block_read_' --implicit-check-not='{{sub_group_shuffle|lane_shuffle}}'

#a = #xegpu.layout<sg_layout = [1, 1], sg_data = [8, 64], inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>
#b_load = #xegpu.layout<sg_layout = [1, 1], sg_data = [64, 64], inst_data = [64, 64], lane_layout = [1, 16], lane_data = [8, 1]>
#b_mma = #xegpu.layout<sg_layout = [1, 1], sg_data = [64, 64], inst_data = [64, 16], lane_layout = [1, 16], lane_data = [8, 1]>
#c = #xegpu.layout<sg_layout = [1, 1], sg_data = [8, 64], inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
#sa = #xegpu.layout<sg_layout = [1, 1], sg_data = [8, 1], inst_data = [8, 1], lane_layout = [8, 1], lane_data = [1, 1]>
#sb = #xegpu.layout<sg_layout = [1, 1], sg_data = [1, 64], inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>
!b = !xegpu.tensor_desc<64x64xf4E2M1FN, #xegpu.block_tdesc_attr<prepacked_vnni = true>>

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // CHECK-LABEL: llvm.func spir_kernelcc @prepacked_fp4_b
    // CHECK: llvm.call {{.*}}intel_sub_group_2d_block_read_32b_32r16x1c
    // CHECK-COUNT-4: llvm.load {{.*}} : !llvm.ptr -> vector<8xi32>
    // CHECK-COUNT-4: llvm.call {{.*}}bdpas
    gpu.func @prepacked_fp4_b(%b: memref<64x64xf4E2M1FN>, %c: memref<8x64xf32>) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
      %bd = xegpu.create_nd_tdesc %b : memref<64x64xf4E2M1FN> -> !b
      %cd = xegpu.create_nd_tdesc %c : memref<8x64xf32> -> !xegpu.tensor_desc<8x64xf32>
      %bv = xegpu.load_nd %bd[0, 0] <{layout = #b_load}> : !b -> vector<64x64xf4E2M1FN>
      // A and both scales are constants so only B exercises block loads.
      %av = arith.constant dense<1.0> : vector<8x64xf4E2M1FN>
      %sa = arith.constant dense<1.0> : vector<8x1xf8E8M0FNU>
      %sb = arith.constant dense<1.0> : vector<1x64xf8E8M0FNU>
      %zero = arith.constant dense<0.0> : vector<8x64xf32>
      %r = xegpu.dpas_mx %av, %bv, %zero scale_a = %sa scale_b = %sb <{layout_a = #a, layout_b = #b_mma, layout_cd = #c, layout_a_scale = #sa, layout_b_scale = #sb}> : (vector<8x64xf4E2M1FN>, vector<64x64xf4E2M1FN>, vector<8x64xf32>, vector<8x1xf8E8M0FNU>, vector<1x64xf8E8M0FNU>) -> vector<8x64xf32>
      xegpu.store_nd %r, %cd[0, 0] <{layout = #c}> : vector<8x64xf32>, !xegpu.tensor_desc<8x64xf32>
      gpu.return
    }
  }
}
