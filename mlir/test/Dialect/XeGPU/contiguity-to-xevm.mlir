// RUN: mlir-opt -xevm-attach-target='chip=bmg' \
// RUN:   -xegpu-propagate-layout="layout-kind=inst" -xegpu-blocking \
// RUN:   -xegpu-propagate-layout="layout-kind=lane" -xegpu-sg-to-lane-distribute \
// RUN:   -canonicalize -cse -convert-xegpu-to-xevm -canonicalize -cse \
// RUN:   -split-input-file %s -o %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=FUNC < %t

// Check the final memory access widths after layout propagation and lowering.
// A run contains elements next to each other in memory.
// Every lane's access must stay inside one run known to be contiguous.
// Lowering accesses the entire per-lane vector from its first element's address.
//
// FUNC checks span each whole function, from its label through gpu.return.

// -----
// Both stores write two elements per lane to stay within each block.
// Six elements per lane would cross the blocks' 16-element boundaries.
// The second store gives only the instruction shape, inst_data = [1, 32].
// Its completed layout also writes two elements per lane for this 96-wide tile.
// CHECK-LABEL: gpu.func @store_matrix_blocked
// CHECK-COUNT-48: llvm.store %{{.*}}, %{{.*}} : vector<2xf32>, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @store_matrix_blocked
// FUNC-NOT: vector<{{[3-9]}}xf32>
// FUNC: gpu.return
gpu.module @test {
gpu.func @store_matrix_blocked(
    %dst: !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 16]>>,
    %dst2: !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 16]>>) {
  %v = arith.constant dense<1.0> : vector<8x96xf32>
  xegpu.store_matrix %v, %dst[0, 0]
      : vector<8x96xf32>, !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 16]>>
  xegpu.store_matrix %v, %dst2[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32]>}>
      : vector<8x96xf32>, !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 16]>>
  gpu.return
}
}

// -----
// The load and store each access one element per lane.
// No power-of-two chunk above one divides the three-element run length.
// Matching the store to the load avoids a shuffle between lanes.
// CHECK-LABEL: gpu.func @load_matrix_blocked
// CHECK-COUNT-48: llvm.load %{{.*}} : !llvm.ptr<3> -> f32
// CHECK-COUNT-48: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @load_matrix_blocked
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC-NOT: llvm.load {{.*}} -> vector
// FUNC-NOT: llvm.store {{.*}} : vector
// FUNC: gpu.return
gpu.module @test {
gpu.func @load_matrix_blocked(
    %src: !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 3]>>,
    %dst: !xegpu.mem_desc<8x96xf32>) {
  %v = xegpu.load_matrix %src[0, 0]
      : !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 3]>> -> vector<8x96xf32>
  %e = math.exp %v : vector<8x96xf32>
  xegpu.store_matrix %e, %dst[0, 0] : vector<8x96xf32>, !xegpu.mem_desc<8x96xf32>
  gpu.return
}
}

// -----
// Both load and store use one element per lane in this case.
// The load's mask bits are not known to be equal.
// A four-element store would require a shuffle that cannot lower for f32.
// CHECK-LABEL: gpu.func @masked_load_uniform_store
// CHECK-COUNT-4: llvm.load %{{.*}} : !llvm.ptr<1> -> f32
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @masked_load_uniform_store
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC-NOT: llvm.store {{.*}} : vector
// FUNC: gpu.return
gpu.module @test {
gpu.func @masked_load_uniform_store(%src: memref<64xf32>, %dst: memref<64xf32>,
                                    %mask: vector<64xi1>) {
  %offsets = vector.step : vector<64xindex>
  %all = arith.constant dense<true> : vector<64xi1>
  %v = xegpu.load %src[%offsets], %mask
      : memref<64xf32>, vector<64xindex>, vector<64xi1> -> vector<64xf32>
  xegpu.store %v, %dst[%offsets], %all
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  gpu.return
}
}

// -----
// The store writes two elements per lane to match the load.
// The load's two-wide memory blocks rule out chunks of four elements.
// CHECK-LABEL: gpu.func @load_matrix_narrow_runs
// CHECK-COUNT-16: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<2xf32>
// CHECK-COUNT-16: llvm.store %{{.*}}, %{{.*}} : vector<2xf32>, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @load_matrix_narrow_runs
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @load_matrix_narrow_runs(
    %src: !xegpu.mem_desc<8x64xf32, #xegpu.mem_layout<block = [8, 2]>>,
    %dst: !xegpu.mem_desc<8x64xf32>) {
  %v = xegpu.load_matrix %src[0, 0]
      : !xegpu.mem_desc<8x64xf32, #xegpu.mem_layout<block = [8, 2]>> -> vector<8x64xf32>
  %e = math.exp %v : vector<8x64xf32>
  xegpu.store_matrix %e, %dst[0, 0] : vector<8x64xf32>, !xegpu.mem_desc<8x64xf32>
  gpu.return
}
}

// -----
// Both stores write one element per lane despite their different offsets.
// The second store's strided offsets rule out any larger per-lane chunk.
// Both stores share the loaded value, so their chunk choices must agree.
// CHECK-LABEL: gpu.func @load_two_stores
// CHECK-COUNT-8: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @load_two_stores
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC-NOT: llvm.store {{.*}} : vector
// FUNC: gpu.return
gpu.module @test {
gpu.func @load_two_stores(%src: memref<64xf32>, %dst: memref<64xf32>,
                          %dst2: memref<128xf32>) {
  %offsets = vector.step : vector<64xindex>
  %all = arith.constant dense<true> : vector<64xi1>
  %v = xegpu.load %src[%offsets], %all
      : memref<64xf32>, vector<64xindex>, vector<64xi1> -> vector<64xf32>
  xegpu.store %v, %dst[%offsets], %all
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  %c2 = arith.constant dense<2> : vector<64xindex>
  %strided = arith.muli %offsets, %c2 : vector<64xindex>
  xegpu.store %v, %dst2[%strided], %all
      : vector<64xf32>, memref<128xf32>, vector<64xindex>, vector<64xi1>
  gpu.return
}
}

// -----
// Both stores write four elements per lane with their consecutive offsets.
// Elementwise ops connect their values without imposing any narrower chunk limit.
// CHECK-LABEL: gpu.func @two_stores_agree
// CHECK-COUNT-2: llvm.load %{{.*}} : !llvm.ptr<1> -> vector<4xf32>
// CHECK-COUNT-2: llvm.store %{{.*}}, %{{.*}} : vector<4xf32>, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @two_stores_agree
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @two_stores_agree(%a: memref<64xf32>, %b: memref<64xf32>,
                           %d1: memref<64xf32>, %d2: memref<64xf32>) {
  %offsets = vector.step : vector<64xindex>
  %all = arith.constant dense<true> : vector<64xi1>
  %x = xegpu.load %a[%offsets], %all
      : memref<64xf32>, vector<64xindex>, vector<64xi1> -> vector<64xf32>
  %y = xegpu.load %b[%offsets], %all
      : memref<64xf32>, vector<64xindex>, vector<64xi1> -> vector<64xf32>
  %s = arith.addf %x, %y : vector<64xf32>
  xegpu.store %s, %d1[%offsets], %all
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  %t = arith.mulf %s, %x : vector<64xf32>
  xegpu.store %t, %d2[%offsets], %all
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  gpu.return
}
}

// -----
// The contiguous store writes four elements per lane; the strided store writes
// one. Each use can copy the constant with its own layout.
// CHECK-LABEL: gpu.func @constant_two_stores
// CHECK-COUNT-1: llvm.store %{{.*}}, %{{.*}} : vector<4xf32>, !llvm.ptr<1>
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @constant_two_stores
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @constant_two_stores(%dst: memref<64xf32>, %dst2: memref<128xf32>) {
  %offsets = vector.step : vector<64xindex>
  %all = arith.constant dense<true> : vector<64xi1>
  %v = arith.constant dense<1.0> : vector<64xf32>
  xegpu.store %v, %dst[%offsets], %all
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  %c2 = arith.constant dense<2> : vector<64xindex>
  %strided = arith.muli %offsets, %c2 : vector<64xindex>
  xegpu.store %v, %dst2[%strided], %all
      : vector<64xf32>, memref<128xf32>, vector<64xindex>, vector<64xi1>
  gpu.return
}
}

// -----
// Both stores match the load's fixed chunk of four elements per lane.
// Having two users does not force a smaller chunk when their constraints agree.
// CHECK-LABEL: gpu.func @anchored_load_two_stores
// CHECK-COUNT-1: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<4xf32>
// CHECK-COUNT-2: llvm.store %{{.*}}, %{{.*}} : vector<4xf32>, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @anchored_load_two_stores
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @anchored_load_two_stores(%src: !xegpu.mem_desc<1x64xf32>,
    %dst: !xegpu.mem_desc<1x64xf32>, %dst2: !xegpu.mem_desc<1x64xf32>) {
  %v = xegpu.load_matrix %src[0, 0]
      <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
      : !xegpu.mem_desc<1x64xf32> -> vector<1x64xf32>
  xegpu.store_matrix %v, %dst[0, 0] : vector<1x64xf32>, !xegpu.mem_desc<1x64xf32>
  xegpu.store_matrix %v, %dst2[0, 0] : vector<1x64xf32>, !xegpu.mem_desc<1x64xf32>
  gpu.return
}
}

// -----
// The store writes one element per lane despite the load's fixed four.
// Four-element chunks would cross block edges in the store's two-wide blocks.
// Lowering cannot move directly between chunks of four and two elements.
// Moving from four f16 elements to one lowers through a single shuffle.
// CHECK-LABEL: gpu.func @anchored_load_narrow_store
// CHECK-COUNT-1: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<4xf16>
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f16, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
gpu.module @test {
gpu.func @anchored_load_narrow_store(%src: !xegpu.mem_desc<1x64xf16>,
    %dst: !xegpu.mem_desc<1x64xf16, #xegpu.mem_layout<block = [1, 2]>>) {
  %v = xegpu.load_matrix %src[0, 0]
      <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
      : !xegpu.mem_desc<1x64xf16> -> vector<1x64xf16>
  xegpu.store_matrix %v, %dst[0, 0]
      : vector<1x64xf16>, !xegpu.mem_desc<1x64xf16, #xegpu.mem_layout<block = [1, 2]>>
  gpu.return
}
}

// -----
// The gather and store both use one element per lane here.
// Unknown mask uniformity limits the gather to one element per lane.
// The shape_cast preserves the innermost size, connecting both ops' chunk choices.
// CHECK-LABEL: gpu.func @masked_load_shape_cast
// CHECK-COUNT-4: llvm.load %{{.*}} : !llvm.ptr<1> -> f32
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @masked_load_shape_cast
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC-NOT: llvm.store {{.*}} : vector
// FUNC: gpu.return
gpu.module @test {
gpu.func @masked_load_shape_cast(%src: memref<64xf32>,
    %dst: !xegpu.mem_desc<1x64xf32>, %mask: vector<64xi1>) {
  %offsets = vector.step : vector<64xindex>
  %v = xegpu.load %src[%offsets], %mask
      : memref<64xf32>, vector<64xindex>, vector<64xi1> -> vector<64xf32>
  %s = vector.shape_cast %v : vector<64xf32> to vector<1x64xf32>
  xegpu.store_matrix %s, %dst[0, 0] : vector<1x64xf32>, !xegpu.mem_desc<1x64xf32>
  gpu.return
}
}

// -----
// Both stores write four elements per lane, matching convert_layout's input layout.
// Its explicit input lane_data fixes that chunk for the shared value.
// CHECK-LABEL: gpu.func @convert_layout_user
// CHECK-COUNT-1: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<4xf32>
// CHECK-COUNT-2: llvm.store %{{.*}}, %{{.*}} : vector<4xf32>, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @convert_layout_user
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @convert_layout_user(%src: !xegpu.mem_desc<1x64xf32>,
    %dst: !xegpu.mem_desc<1x64xf32>, %dst2: !xegpu.mem_desc<1x64xf32>) {
  %v = xegpu.load_matrix %src[0, 0]
      <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
      : !xegpu.mem_desc<1x64xf32> -> vector<1x64xf32>
  xegpu.store_matrix %v, %dst[0, 0] : vector<1x64xf32>, !xegpu.mem_desc<1x64xf32>
  %c = xegpu.convert_layout %v
      <{input_layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>,
        target_layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
      : vector<1x64xf32>
  xegpu.store_matrix %c, %dst2[0, 0] : vector<1x64xf32>, !xegpu.mem_desc<1x64xf32>
  gpu.return
}
}

// -----
// The store writes one element per lane into its two-wide memory blocks.
// Its convert_layout producer fixes four elements per lane in the target layout.
// That fixed chunk cannot divide the store's two-element run length.
// CHECK-LABEL: gpu.func @convert_layout_result
// CHECK-COUNT-1: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<4xf16>
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f16, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
gpu.module @test {
gpu.func @convert_layout_result(%src: !xegpu.mem_desc<1x64xf16>,
    %dst: !xegpu.mem_desc<1x64xf16, #xegpu.mem_layout<block = [1, 2]>>) {
  %v = xegpu.load_matrix %src[0, 0]
      <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
      : !xegpu.mem_desc<1x64xf16> -> vector<1x64xf16>
  %c = xegpu.convert_layout %v
      <{input_layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>,
        target_layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
      : vector<1x64xf16>
  xegpu.store_matrix %c, %dst[0, 0]
      : vector<1x64xf16>, !xegpu.mem_desc<1x64xf16, #xegpu.mem_layout<block = [1, 2]>>
  gpu.return
}
}

// -----
// The store uses one element per lane because the walk stops at transpose.
// Two elements per store lane would require packing the load's outer dimension.
// CHECK-LABEL: gpu.func @transpose_then_store
// CHECK-COUNT-2: llvm.load %{{.*}} : !llvm.ptr<3> -> f32
// CHECK-COUNT-2: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @transpose_then_store
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @transpose_then_store(%src: !xegpu.mem_desc<32x1xf32>,
                               %dst: !xegpu.mem_desc<1x32xf32>) {
  %v = xegpu.load_matrix %src[0, 0] : !xegpu.mem_desc<32x1xf32> -> vector<32x1xf32>
  %t = vector.transpose %v, [1, 0] : vector<32x1xf32> to vector<1x32xf32>
  xegpu.store_matrix %t, %dst[0, 0] : vector<1x32xf32>, !xegpu.mem_desc<1x32xf32>
  gpu.return
}
}

// -----
// The gather and store both use one element per lane here.
// Reducing an outer dimension preserves the innermost size and connects their
// chunk choices. Unknown mask uniformity limits the gather's chunk to one.
// CHECK-LABEL: gpu.func @reduction_keeps_inner
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @reduction_keeps_inner
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC-NOT: llvm.load {{.*}} -> vector
// FUNC-NOT: llvm.store {{.*}} : vector
// FUNC: gpu.return
gpu.module @test {
gpu.func @reduction_keeps_inner(%src: memref<1024xf32>, %dst: memref<64xf32>,
                                %mask: vector<16x64xi1>) {
  %step = vector.step : vector<1024xindex>
  %offsets = vector.shape_cast %step : vector<1024xindex> to vector<16x64xindex>
  %x = xegpu.load %src[%offsets], %mask
      : memref<1024xf32>, vector<16x64xindex>, vector<16x64xi1> -> vector<16x64xf32>
  %acc = arith.constant dense<0.0> : vector<64xf32>
  %r = vector.multi_reduction <add>, %x, %acc [0] : vector<16x64xf32> to vector<64xf32>
  %o = vector.step : vector<64xindex>
  %all = arith.constant dense<true> : vector<64xi1>
  xegpu.store %r, %dst[%o], %all
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  gpu.return
}
}

// -----
// The store writes two f32 elements per lane after the bitcast.
// That matches the load's fixed chunk of four f16 elements per lane.
// Scaling by element widths expresses both chunk counts in the same units.
// CHECK-LABEL: gpu.func @bitcast_fixed_load
// CHECK-COUNT-1: llvm.load %{{.*}} : !llvm.ptr<1> -> vector<4xf16>
// CHECK-COUNT-1: llvm.store %{{.*}}, %{{.*}} : vector<2xf32>, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @bitcast_fixed_load
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @bitcast_fixed_load(%src: memref<64xf16>, %dst: memref<32xf32>) {
  %o = vector.step : vector<64xindex>
  %m = arith.constant dense<true> : vector<64xi1>
  %v = xegpu.load %src[%o], %m
      <{contiguity = 64 : i64, layout = #xegpu.layout<inst_data = [64], lane_layout = [16], lane_data = [4]>}>
      : memref<64xf16>, vector<64xindex>, vector<64xi1> -> vector<64xf16>
  %b = vector.bitcast %v : vector<64xf16> to vector<32xf32>
  %od = vector.step : vector<32xindex>
  %md = arith.constant dense<true> : vector<32xi1>
  xegpu.store %b, %dst[%od], %md <{contiguity = 32 : i64}>
      : vector<32xf32>, memref<32xf32>, vector<32xindex>, vector<32xi1>
  gpu.return
}
}

// -----
// The store writes two f16 elements per lane after the bitcast.
// Unknown mask uniformity limits the gather to one f32 element per lane.
// Scaling this limit by element widths allows the two-element f16 chunk.
// CHECK-LABEL: gpu.func @bitcast_masked_load
// CHECK-COUNT-4: llvm.load %{{.*}} : !llvm.ptr<1> -> f32
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : vector<2xf16>, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @bitcast_masked_load
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @bitcast_masked_load(%src: memref<64xf32>, %dst: memref<128xf16>,
                              %mask: vector<64xi1>) {
  %o = vector.step : vector<64xindex>
  %v = xegpu.load %src[%o], %mask
      : memref<64xf32>, vector<64xindex>, vector<64xi1> -> vector<64xf32>
  %b = vector.bitcast %v : vector<64xf32> to vector<128xf16>
  %od = vector.step : vector<128xindex>
  %md = arith.constant dense<true> : vector<128xi1>
  xegpu.store %b, %dst[%od], %md
      : vector<128xf16>, memref<128xf16>, vector<128xindex>, vector<128xi1>
  gpu.return
}
}

// -----
// The store chooses two f32 elements per lane independently of the load.
// The load's fixed one-element f16 chunk is only half an f32 element.
// Skip that fixed count because no whole-element f32 chunk can match it.
// Moving from one to four f16 elements per lane can lower.
// CHECK-LABEL: gpu.func @bitcast_fractional_fixed
// CHECK-COUNT-1: llvm.store %{{.*}}, %{{.*}} : vector<2xf32>, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
gpu.module @test {
gpu.func @bitcast_fractional_fixed(%src: memref<64xf16>, %dst: memref<32xf32>) {
  %o = vector.step : vector<64xindex>
  %m = arith.constant dense<true> : vector<64xi1>
  %v = xegpu.load %src[%o], %m
      <{contiguity = 64 : i64, layout = #xegpu.layout<inst_data = [64], lane_layout = [16], lane_data = [1]>}>
      : memref<64xf16>, vector<64xindex>, vector<64xi1> -> vector<64xf16>
  %b = vector.bitcast %v : vector<64xf16> to vector<32xf32>
  %od = vector.step : vector<32xindex>
  %md = arith.constant dense<true> : vector<32xi1>
  xegpu.store %b, %dst[%od], %md <{contiguity = 32 : i64}>
      : vector<32xf32>, memref<32xf32>, vector<32xindex>, vector<32xi1>
  gpu.return
}
}

// -----
// The store writes one f32 element per lane after the bitcast.
// Unknown mask uniformity limits the gather to one f16 element per lane.
// This becomes a fractional f32 limit, which permits only a one-element chunk.
// CHECK-LABEL: gpu.func @bitcast_fractional_limit
// CHECK-COUNT-4: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr<1>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
gpu.module @test {
gpu.func @bitcast_fractional_limit(%src: memref<128xf16>, %dst: memref<64xf32>,
                                   %mask: vector<128xi1>) {
  %o = vector.step : vector<128xindex>
  %v = xegpu.load %src[%o], %mask
      : memref<128xf16>, vector<128xindex>, vector<128xi1> -> vector<128xf16>
  %b = vector.bitcast %v : vector<128xf16> to vector<64xf32>
  %od = vector.step : vector<64xindex>
  %md = arith.constant dense<true> : vector<64xi1>
  xegpu.store %b, %dst[%od], %md
      : vector<64xf32>, memref<64xf32>, vector<64xindex>, vector<64xi1>
  gpu.return
}
}

// -----
// The store keeps two-element chunks from the load's explicit anchor layout.
// Sign extension to i16 gives eight vector<2xi16> stores without a lane shuffle.
// CHECK-LABEL: gpu.func @store_matrix_after_anchored_load_nd
// CHECK: xevm.blockload2d
// CHECK-COUNT-8: llvm.store %{{.*}}, %{{.*}} : vector<2xi16>, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @store_matrix_after_anchored_load_nd
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @store_matrix_after_anchored_load_nd(%src: memref<8x32xi8>,
                                             %dst: !xegpu.mem_desc<8x32xi16>) {
  %td = xegpu.create_nd_tdesc %src : memref<8x32xi8> -> !xegpu.tensor_desc<8x32xi8>
  %v = xegpu.load_nd %td[0, 0]
      <{layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
      : !xegpu.tensor_desc<8x32xi8> -> vector<8x32xi8>
  %w = arith.extsi %v : vector<8x32xi8> to vector<8x32xi16>
  xegpu.store_matrix %w, %dst[0, 0] : vector<8x32xi16>, !xegpu.mem_desc<8x32xi16>
  gpu.return
}
}

// -----
// Native packing gives the unanchored i8 load a two-element innermost chunk.
// The i16 store uses eight vector<2xi16> writes without a lane shuffle.
// CHECK-LABEL: gpu.func @store_matrix_after_native_load_nd
// CHECK-COUNT-8: llvm.store %{{.*}}, %{{.*}} : vector<2xi16>, !llvm.ptr<3>
// CHECK-NOT: llvm.store
// CHECK: gpu.return
// FUNC-LABEL: gpu.func @store_matrix_after_native_load_nd
// FUNC-NOT: xevm.bitcast_shuffle
// FUNC: gpu.return
gpu.module @test {
gpu.func @store_matrix_after_native_load_nd(%src: memref<8x32xi8>,
                                           %dst: !xegpu.mem_desc<8x32xi16>) {
  %td = xegpu.create_nd_tdesc %src : memref<8x32xi8> -> !xegpu.tensor_desc<8x32xi8>
  %v = xegpu.load_nd %td[0, 0] : !xegpu.tensor_desc<8x32xi8> -> vector<8x32xi8>
  %w = arith.extsi %v : vector<8x32xi8> to vector<8x32xi16>
  xegpu.store_matrix %w, %dst[0, 0] : vector<8x32xi16>, !xegpu.mem_desc<8x32xi16>
  gpu.return
}
}
