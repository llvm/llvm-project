// RUN: mlir-opt %s --pass-pipeline="builtin.module(xevm-attach-target{chip=cri},gpu.module(xegpu-propagate-layout{layout-kind=inst},xegpu-optimize-peephole,cse,xegpu-sg-to-lane-distribute,cse))" | FileCheck %s

// Subgroup-level input is not blocked. The lane layouts come from the inst_data
// propagation, and later passes recover them from the anchor ops.
gpu.module @test {
  // The 2-D reduction to a scalar is reduced inside each lane, then across lanes.
  // CHECK-LABEL: gpu.func @reduce_to_scalar
  // CHECK: %[[LOAD:.*]] = xegpu.load_nd {{.*}} -> vector<8xf32>
  // CHECK: vector.reduction <add>, %{{.*}}, %{{.*}} : vector<8xf32> into f32
  // CHECK: gpu.shuffle xor
  // CHECK-NOT: xegpu.convert_layout
  // CHECK: memref.store
  gpu.func @reduce_to_scalar(%src: memref<8x16xf32>, %dst: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %acc = arith.constant 0.0 : f32
    %td = xegpu.create_nd_tdesc %src : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
    %v = xegpu.load_nd %td[0, 0] : !xegpu.tensor_desc<8x16xf32> -> vector<8x16xf32>
    %r = vector.multi_reduction <add>, %v, %acc [0, 1] : vector<8x16xf32> to f32
    memref.store %r, %dst[%c0] : memref<4xf32>
    gpu.return
  }

  // An anchor that has only lane fields keeps them.
  // CHECK-LABEL: gpu.func @lane_only_anchor
  // CHECK: xegpu.load {{.*}} : memref<256xf32>, vector<1xindex>, vector<1xi1> -> vector<1xf32>
  // CHECK: xegpu.store {{.*}} : vector<1xf32>, memref<256xf32>, vector<1xindex>, vector<1xi1>
  gpu.func @lane_only_anchor(%src: memref<256xf32>, %dst: memref<256xf32>) {
    %off = arith.constant dense<0> : vector<16xindex>
    %mask = arith.constant dense<true> : vector<16xi1>
    %v = xegpu.load %src[%off], %mask : memref<256xf32>, vector<16xindex>, vector<16xi1> -> vector<16xf32>
    xegpu.store %v, %dst[%off], %mask <{layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}>
      : vector<16xf32>, memref<256xf32>, vector<16xindex>, vector<16xi1>
    gpu.return
  }
}
