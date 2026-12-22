// RUN: mlir-opt -xevm-attach-target='chip=bmg' \
// RUN:   -xegpu-propagate-layout="layout-kind=inst" -xegpu-blocking \
// RUN:   -xegpu-propagate-layout="layout-kind=lane" -xegpu-sg-to-lane-distribute \
// RUN:   -canonicalize -cse -convert-xegpu-to-xevm -canonicalize -cse \
// RUN:   -split-input-file %s -o %t
// RUN: FileCheck %s < %t
// RUN: FileCheck %s --check-prefix=FUNC < %t

// From contiguity to the final memory accesses. Each lane's access must stay
// inside one proven contiguous run. Lowering reads or writes the whole
// per-lane vector at the address of its first element.
//
// FUNC checks cover a whole function, from its label to its gpu.return.

// -----
// 16-wide blocks, 96-wide tile: 6 elements per lane would cross a block edge,
// so every lane writes 2. The second store gives only inst_data = [1, 32]. Its
// completed layout also writes 2 elements per lane.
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
// 3-wide blocks: runs of 3 hold no chunk of 2, so the load reads one element
// per lane. The store could write two, but it follows the load, so no lane
// shuffle is needed.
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
// The load's mask is not known to be uniform, so it reads one element per
// lane. The store's mask is uniform, but the store follows the load. Writing
// 4 elements per lane would need a lane shuffle that the lowering rejects.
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
// 2-wide blocks give the load runs of 2. The store could write 4 elements
// per lane, but it follows the load and writes 2.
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
// The loaded value has two stores, and only the first has contiguous offsets.
// The value takes one layout, so both stores use the same lane_data. The
// second allows one element per lane, so both write one.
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
// Two stores of values joined by elementwise ops, both with contiguous offsets.
// They agree, so both write 4 elements per lane.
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
// A constant can be copied for each user, so its two stores choose
// separately: 4 elements per lane for the contiguous one, 1 for the other.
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
// The load's anchor fixes 4 elements per lane. Both stores can write 4, so
// they match it, even though the loaded value has two users.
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
// The load's anchor fixes 4 elements per lane, but 2-wide blocks allow the
// store at most 2. The lowering cannot repack between 4 and 2, so the store
// writes one element per lane. The repack from 4 x f16 to 1 is one shuffle.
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
// A shape_cast that keeps the innermost size joins the gather to the store.
// The gather's mask is not known to be uniform, so both use one element per
// lane.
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
// A convert_layout user states its input lane_data (4), so it counts as fixed.
// Both stores match it.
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
// The stored value comes from a convert_layout whose target fixes 4 elements
// per lane. 2-wide blocks allow the store at most 2, so it writes 1.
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
// The walk does not know a transpose, so the store writes one element per
// lane. Two would move to the load's outer dim, which it cannot pack.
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
// A reduction over an outer dim keeps the innermost lane_data, so the walk
// joins the gather to the store. The gather's mask is not known to be uniform,
// so both use one element per lane.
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
// A bitcast joins its source and result, with counts scaled by the element
// widths. The load's anchor fixes 4 f16 per lane, which is 2 f32, so the store
// writes 2 f32 per lane.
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
// The gather's mask is not known to be uniform, so it reads 1 f32 per lane.
// That is 2 f16, so the store of the bitcast writes 2 f16 per lane.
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
// The load's anchor fixes 1 f16 per lane, which is half an f32. No f32 chunk
// matches that, so the fixed count is skipped and the store keeps its own
// choice: 2 f32 per lane. The repack from 1 to 4 f16 per lane lowers.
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
// The gather's mask is not known to be uniform, so it reads 1 f16 per lane,
// which is half an f32. A limit that is not a whole number of f32 allows only
// 1, so the store writes 1 f32 per lane.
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
// A plain 8-bit load_nd holds 2 elements per lane, here set by its anchor. The
// extension and the store keep that grouping, so no lane shuffle is needed.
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
// The same without an anchor: the load_nd's native packing gives 2 elements
// per lane for 8 bits.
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
