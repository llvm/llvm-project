// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -split-input-file -verify-diagnostics %s | FileCheck %s

// Prefetch two iterations ahead of a load indexed by the induction variable:
// iterations 0 and 1 before the loop, and iteration k + 2 right before the
// load. The prefetch has its own descriptor and no layout.
// CHECK-LABEL: gpu.func @distance_2
// CHECK-SAME:    (%[[SRC:.*]]: memref<256x1024xf16>, %[[M:.*]]: index)
// CHECK:         %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[LOAD_DESC:.*]] = xegpu.create_nd_tdesc %[[SRC]]
// CHECK:         %[[PF_DESC:.*]] = xegpu.create_nd_tdesc %[[SRC]] : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
// CHECK:         xegpu.prefetch_nd %[[PF_DESC]][%[[M]], %[[C0]]] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<cached>, l3_hint = #xegpu.cache_hint<cached>}> : !xegpu.tensor_desc<32x32xf16>
// CHECK:         %[[C32:.*]] = arith.constant 32 : index
// CHECK:         xegpu.prefetch_nd %[[PF_DESC]][%[[M]], %[[C32]]]
// CHECK:         scf.for %[[K:.*]] = %[[C0]] to
// CHECK:           %[[C64:.*]] = arith.constant 64 : index
// CHECK:           %[[NEXT:.*]] = arith.addi %[[K]], %[[C64]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF_DESC]][%[[M]], %[[NEXT]]]
// CHECK-NEXT:      xegpu.load_nd %[[LOAD_DESC]][%[[M]], %[[K]]]
// CHECK:         }
// CHECK-NOT:     xegpu.prefetch =
gpu.module @test {
  gpu.func @distance_2(%src: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 2>}
    gpu.return
  }
}

// -----

// The offset of A is computed in the loop body from the induction variable.
// S is indexed by an iter_arg advancing by a loop-invariant step each
// iteration, and its per-load distance of 1 overrides the loop's 2. Each
// in-loop prefetch is placed right before its load.
// CHECK-LABEL: gpu.func @secondary_iv
// CHECK-SAME:    (%[[A:.*]]: memref<256x1024xf16>, %[[S:.*]]: memref<256x64xf16>, %[[M:.*]]: index, %[[SSTEP:.*]]: index)
// CHECK:         %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[A_DESC:.*]] = xegpu.create_nd_tdesc %[[A]]
// CHECK:         %[[S_DESC:.*]] = xegpu.create_nd_tdesc %[[S]]
// CHECK:         %[[PF_A:.*]] = xegpu.create_nd_tdesc %[[A]]
// CHECK:         %[[PF_S:.*]] = xegpu.create_nd_tdesc %[[S]]
// CHECK:         %[[A0:.*]] = arith.addi %[[C0]], %[[C0]] : index
// CHECK:         xegpu.prefetch_nd %[[PF_A]][%[[M]], %[[A0]]]
// CHECK:         xegpu.prefetch_nd %[[PF_S]][%[[M]], %[[C0]]]
// CHECK:         %[[C32:.*]] = arith.constant 32 : index
// CHECK:         %[[A1:.*]] = arith.addi %[[C32]], %[[C0]] : index
// CHECK:         xegpu.prefetch_nd %[[PF_A]][%[[M]], %[[A1]]]
// CHECK-NEXT:    scf.for %[[K:.*]] = {{.*}} iter_args(%[[KS:.*]] = %[[C0]])
// CHECK:           %[[C64:.*]] = arith.constant 64 : index
// CHECK:           %[[KA:.*]] = arith.addi %[[K]], %[[C64]] : index
// CHECK:           %[[OA:.*]] = arith.addi %[[KA]], %[[C0]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF_A]][%[[M]], %[[OA]]]
// CHECK-NEXT:      xegpu.load_nd %[[A_DESC]]
// CHECK:           %[[KS1:.*]] = arith.addi %[[KS]], %[[SSTEP]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF_S]][%[[M]], %[[KS1]]]
// CHECK-NEXT:      xegpu.load_nd %[[S_DESC]]
gpu.module @test {
  gpu.func @secondary_iv(%a: memref<256x1024xf16>, %s: memref<256x64xf16>, %m: index, %sstep: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %a_desc = xegpu.create_nd_tdesc %a : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %s_desc = xegpu.create_nd_tdesc %s : memref<256x64xf16> -> !xegpu.tensor_desc<32x16xf16>
    %r = scf.for %k = %c0 to %c1024 step %c32 iter_args(%ks = %c0) -> (index) {
      %off = arith.addi %k, %c0 : index
      %va = xegpu.load_nd %a_desc[%m, %off] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %vs = xegpu.load_nd %s_desc[%m, %ks] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>} : !xegpu.tensor_desc<32x16xf16> -> vector<32x16xf16>
      "test.use"(%va, %vs) : (vector<32x32xf16>, vector<32x16xf16>) -> ()
      %ks_next = arith.addi %ks, %sstep : index
      scf.yield %ks_next : index
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 2>}
    gpu.return
  }
}

// -----

// The loop runs 2 iterations but the distance is 3: the prologue only
// prefetches the 2 iterations that execute, and no iteration has a later one
// to prefetch. The zero-trip loop gets neither a descriptor nor a prefetch.
// CHECK-LABEL: gpu.func @trip_count_below_distance
// CHECK-COUNT-2: xegpu.prefetch_nd
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK:         scf.for %{{.*}} = %[[C0:[^ ]+]] to
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK-NOT:     xegpu.create_nd_tdesc
// CHECK:         scf.for %{{.*}} = %[[C0]] to %[[C0]]
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @trip_count_below_distance(%src: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c64 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 3>}
    scf.for %k = %c0 to %c0 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// An unknown trip count does not introduce runtime checks in the prologue.
// CHECK-LABEL: gpu.func @dynamic_trip_count
// CHECK-SAME:    (%[[SRC:.*]]: memref<256x1024xf16>, %[[M:.*]]: index, %[[LB:.*]]: index, %[[UB:.*]]: index)
// CHECK:         %[[STEP:.*]] = arith.constant 32 : index
// CHECK:         %[[DESC:.*]] = xegpu.create_nd_tdesc %[[SRC]]
// CHECK-NEXT:    %[[PF:.*]] = xegpu.create_nd_tdesc %[[SRC]]
// CHECK-NEXT:    xegpu.prefetch_nd %[[PF]][%[[M]], %[[LB]]]
// CHECK-NEXT:    %[[LB1:.*]] = arith.addi %[[LB]], %[[STEP]] : index
// CHECK-NEXT:    xegpu.prefetch_nd %[[PF]][%[[M]], %[[LB1]]]
// CHECK-NEXT:    scf.for unsigned %[[K:.*]] = %[[LB]] to %[[UB]]
// CHECK-NOT:       scf.if
// CHECK:           xegpu.prefetch_nd %[[PF]]
// CHECK-NEXT:      xegpu.load_nd %[[DESC]][%[[M]], %[[K]]]
gpu.module @test {
  gpu.func @dynamic_trip_count(%src: memref<256x1024xf16>, %m: index, %lb: index, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for unsigned %k = %lb to %ub step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 2>}
    gpu.return
  }
}

// -----

// A per-load distance of 0 disables prefetching for that load, overriding the
// loop's distance. The attribute is still removed.
// CHECK-LABEL: gpu.func @negative_distance_zero
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK-NOT:     xegpu.prefetch =
gpu.module @test {
  gpu.func @negative_distance_zero(%src: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 0>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// Neither a multiplicative recurrence nor a vector recurrence is supported
// as a secondary induction variable.
// CHECK-LABEL: gpu.func @negative_non_iv_offset
// CHECK-NOT:     xegpu.prefetch_nd
gpu.module @test {
  gpu.func @negative_non_iv_offset(%src: memref<256x1024xf16>, %m: index, %init: vector<2xindex>, %inc: vector<2xindex>) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %r:2 = scf.for %k = %c0 to %c1024 step %c32 iter_args(%x = %c0, %p = %init) -> (index, vector<2xindex>) {
      %v = xegpu.load_nd %desc[%m, %x] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %row = vector.extract %p[0] : index from vector<2xindex>
      %w = xegpu.load_nd %desc[%row, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v, %w) : (vector<32x32xf16>, vector<32x32xf16>) -> ()
      %x_next = arith.muli %x, %c32 : index
      %p_next = arith.addi %p, %inc : vector<2xindex>
      scf.yield %x_next, %p_next : index, vector<2xindex>
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// Offsets that do not depend on an induction variable read the same tile every
// iteration, which is in cache after the first load.
// CHECK-LABEL: gpu.func @negative_loop_invariant_offset
// CHECK-NOT:     xegpu.prefetch_nd
gpu.module @test {
  gpu.func @negative_loop_invariant_offset(%src: memref<256x1024xf16>, %m: index, %n: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[0, 0] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %w = xegpu.load_nd %desc[%m, %n] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v, %w) : (vector<32x32xf16>, vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// No 2D block prefetch covers the tile: 8-bit prefetches need 32-byte wide
// blocks, and this tile is 16 bytes wide. Rank-one tiles are also unsupported.
// CHECK-LABEL: gpu.func @negative_tile_too_narrow
// CHECK-NOT:     xegpu.prefetch_nd
gpu.module @test {
  gpu.func @negative_tile_too_narrow(%src: memref<256x1024xi8>, %linear: memref<1024xf32>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xi8> -> !xegpu.tensor_desc<32x16xi8>
    %rank_one = xegpu.create_nd_tdesc %linear : memref<1024xf32> -> !xegpu.tensor_desc<16xf32>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x16xi8> -> vector<32x16xi8>
      %w = xegpu.load_nd %rank_one[%k] : !xegpu.tensor_desc<16xf32> -> vector<16xf32>
      "test.use"(%v, %w) : (vector<32x16xi8>, vector<16xf32>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// Without known_block_size the subgroup count is unknown, so no prefetch layout
// can be assigned and the load is not prefetched.
// CHECK-LABEL: gpu.func @negative_unknown_block_size
// CHECK-NOT:     xegpu.prefetch_nd
gpu.module @test {
  gpu.func @negative_unknown_block_size(%src: memref<256x1024xf16>, %ub: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %desc[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// The policy layout is copied to every prefetch of the load, independent of
// the load's own layout.
// CHECK-LABEL: gpu.func @policy_layout
// CHECK:         xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 32], inst_data = [8, 16]>
// CHECK:         scf.for
// CHECK:           xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 32], inst_data = [8, 16]>
// CHECK-NEXT:      xegpu.load_nd {{.*}}layout = #xegpu.layout<inst_data = [16, 16]>
// CHECK-NOT:       xegpu.prefetch =
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @policy_layout(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %desc[0, %k] <{layout = #xegpu.layout<inst_data = [16, 16]>}> {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 32], inst_data = [8, 16]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// The distance defaults to 1 on a loop policy, and on a load policy when the
// loop has none. A load without any policy is not prefetched, and an explicit
// distance of 0 on the loop is inherited.
// CHECK-LABEL: gpu.func @default_distance
// CHECK:         xegpu.prefetch_nd %{{.*}}[0, %{{.*}}]
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK:         scf.for %[[K:[^ ]+]] = {{.*}} step %[[STEP:[^ ]+]]
// CHECK-NEXT:      %[[K1:.*]] = arith.addi %[[K]], %[[STEP]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %{{.*}}[0, %[[K1]]]
// CHECK-NEXT:      xegpu.load_nd
// CHECK:         xegpu.prefetch_nd %{{.*}}[32, %{{.*}}]
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK:         scf.for
// CHECK:           xegpu.prefetch_nd %{{.*}}[32, %{{.*}}]
// CHECK-NEXT:      xegpu.load_nd %{{.*}}[32,
// CHECK-NEXT:      xegpu.load_nd %{{.*}}[64,
// CHECK:         scf.for
// CHECK-NOT:       xegpu.prefetch_nd
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @default_distance(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %desc[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<placement = near_load>}
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %desc[32, %k] {xegpu.prefetch = #xegpu.prefetch_policy<placement = near_load>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %w = xegpu.load_nd %desc[64, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v, %w) : (vector<32x32xf16>, vector<32x32xf16>) -> ()
    }
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %desc[96, %k] {xegpu.prefetch = #xegpu.prefetch_policy<placement = loop_start>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 0>}
    gpu.return
  }
}

// -----

// A policy layout over 2 of the kernel's 4 subgroups: only subgroups 0 and 1
// issue the prefetches, in the prologue and in the loop. The offsets are
// computed outside the guard.
// CHECK-LABEL: gpu.func @policy_layout_subset
// CHECK:         %[[SG0:.*]] = gpu.subgroup_id : index
// CHECK:         %[[C2:.*]] = arith.constant 2 : index
// CHECK:         %[[IN0:.*]] = arith.cmpi ult, %[[SG0]], %[[C2]] : index
// CHECK:         scf.if %[[IN0]] {
// CHECK-NEXT:      xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>
// CHECK-NEXT:    } {sg_id_range = #xegpu.range<[0 : i64, 2 : i64]>}
// CHECK:         scf.for %[[K:[^ ]+]] = {{.*}} step %[[STEP:[^ ]+]]
// CHECK-NEXT:      %[[K1:.*]] = arith.addi %[[K]], %[[STEP]] : index
// CHECK-NEXT:      %[[SG:.*]] = gpu.subgroup_id : index
// CHECK-NEXT:      %[[C2_1:.*]] = arith.constant 2 : index
// CHECK-NEXT:      %[[IN:.*]] = arith.cmpi ult, %[[SG]], %[[C2_1]] : index
// CHECK-NEXT:      scf.if %[[IN]] {
// CHECK-NEXT:        xegpu.prefetch_nd %{{.*}}[0, %[[K1]]] {{.*}}layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>
// CHECK-NEXT:      } {sg_id_range = #xegpu.range<[0 : i64, 2 : i64]>}
// CHECK-NEXT:      xegpu.load_nd
gpu.module @test {
  gpu.func @policy_layout_subset(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 64, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    }
    gpu.return
  }
}

// -----

// Inside sg_id_range [2, 6), a layout over 2 subgroups is issued by subgroups
// 2 and 3.
// CHECK-LABEL: gpu.func @policy_layout_subset_in_range
// CHECK:         scf.for
// CHECK:           %[[SG:.*]] = gpu.subgroup_id : index
// CHECK-NEXT:      %[[C4:.*]] = arith.constant 4 : index
// CHECK-NEXT:      %[[IN:.*]] = arith.cmpi ult, %[[SG]], %[[C4]] : index
// CHECK-NEXT:      scf.if %[[IN]] {
// CHECK-NEXT:        xegpu.prefetch_nd
// CHECK-NEXT:      } {sg_id_range = #xegpu.range<[2 : i64, 4 : i64]>}
gpu.module @test {
  gpu.func @policy_layout_subset_in_range(%src: memref<256x1024xf16>, %ub: index, %cond: i1) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.if %cond {
      scf.for %k = %c0 to %ub step %c32 {
        %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
        "test.use"(%v) : (vector<32x32xf16>) -> ()
      }
    } {sg_id_range = #xegpu.range<[2, 6]>}
    gpu.return
  }
}

// -----

// A loop_start loop places A and B's prefetches at the start of the body in
// load order, sharing the advanced induction variable. C overrides the
// placement and distance and is prefetched right before its load. D opts out
// with a distance of 0.
// CHECK-LABEL: gpu.func @loop_start_placement
// CHECK-SAME:    %[[A:[^:]+]]: memref<256x1024xf16>, %[[B:[^:]+]]: memref<256x1024xf16>, %[[C:[^:]+]]: memref<256x1024xf16>
// CHECK:         %[[AD:[^ ]+]] = xegpu.create_nd_tdesc %[[A]]
// CHECK:         %[[BD:[^ ]+]] = xegpu.create_nd_tdesc %[[B]]
// CHECK:         %[[CD:[^ ]+]] = xegpu.create_nd_tdesc %[[C]]
// CHECK:         %[[AP:[^ ]+]] = xegpu.create_nd_tdesc %[[A]]
// CHECK:         %[[BP:[^ ]+]] = xegpu.create_nd_tdesc %[[B]]
// CHECK:         %[[CP:[^ ]+]] = xegpu.create_nd_tdesc %[[C]]
// CHECK-NOT:     xegpu.create_nd_tdesc
// CHECK:         xegpu.prefetch_nd %[[AP]]
// CHECK-NEXT:    xegpu.prefetch_nd %[[BP]]
// CHECK-NEXT:    xegpu.prefetch_nd %[[CP]]
// CHECK:         xegpu.prefetch_nd %[[AP]]
// CHECK-NEXT:    xegpu.prefetch_nd %[[BP]]
// CHECK-NEXT:    scf.for %[[K:[^ ]+]] =
// CHECK:           %[[C64:[^ ]+]] = arith.constant 64 : index
// CHECK-NEXT:      %[[K2:[^ ]+]] = arith.addi %[[K]], %[[C64]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[AP]][0, %[[K2]]]
// CHECK-NEXT:      xegpu.prefetch_nd %[[BP]][0, %[[K2]]]
// CHECK-NEXT:      xegpu.load_nd %[[AD]][0, %[[K]]]
// CHECK-NEXT:      xegpu.load_nd %[[BD]][0, %[[K]]]
// CHECK-NEXT:      %[[K1:[^ ]+]] = arith.addi %[[K]], %{{.*}} : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[CP]][0, %[[K1]]]
// CHECK-NEXT:      xegpu.load_nd %[[CD]][0, %[[K]]]
// CHECK-NEXT:      xegpu.load_nd %[[AD]][32, %[[K]]]
// CHECK-NOT:       xegpu.prefetch =
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @loop_start_placement(%a: memref<256x1024xf16>, %b: memref<256x1024xf16>, %c: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %ad = xegpu.create_nd_tdesc %a : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %bd = xegpu.create_nd_tdesc %b : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %cd = xegpu.create_nd_tdesc %c : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %va = xegpu.load_nd %ad[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %vb = xegpu.load_nd %bd[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %vc = xegpu.load_nd %cd[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, placement = near_load>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %vd = xegpu.load_nd %ad[32, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 0>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%va, %vb, %vc, %vd) : (vector<32x32xf16>, vector<32x32xf16>, vector<32x32xf16>, vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 2, placement = loop_start>}
    gpu.return
  }
}

// -----

// A load can move its prefetch to the start of the body of a near_load loop,
// inheriting the loop's distance. B's prefetch then comes before A's.
// CHECK-LABEL: gpu.func @loop_start_override
// CHECK-SAME:    %[[A:[^:]+]]: memref<256x1024xf16>, %[[B:[^:]+]]: memref<256x1024xf16>
// CHECK-COUNT-2: xegpu.create_nd_tdesc
// CHECK:         %[[AP:[^ ]+]] = xegpu.create_nd_tdesc %[[A]]
// CHECK:         %[[BP:[^ ]+]] = xegpu.create_nd_tdesc %[[B]]
// CHECK:         scf.for %[[K:[^ ]+]] = %{{.*}} to %{{.*}} step %[[STEP:[^ ]+]]
// CHECK-NEXT:      %[[K1:[^ ]+]] = arith.addi %[[K]], %[[STEP]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[BP]][0, %[[K1]]]
// CHECK-NEXT:      xegpu.prefetch_nd %[[AP]][0, %[[K1]]]
// CHECK-NEXT:      xegpu.load_nd
// CHECK-NEXT:      xegpu.load_nd
gpu.module @test {
  gpu.func @loop_start_override(%a: memref<256x1024xf16>, %b: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %ad = xegpu.create_nd_tdesc %a : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %bd = xegpu.create_nd_tdesc %b : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %va = xegpu.load_nd %ad[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %vb = xegpu.load_nd %bd[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<placement = loop_start>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%va, %vb) : (vector<32x32xf16>, vector<32x32xf16>) -> ()
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

func.func @invalid_not_a_policy(%lb: index, %ub: index, %step: index) {
  // expected-error @below {{expected xegpu.prefetch to be a #xegpu.prefetch_policy}}
  scf.for %iv = %lb to %ub step %step {
  } {xegpu.prefetch = 1 : i64}
  return
}

// -----

func.func @invalid_negative_distance(%lb: index, %ub: index, %step: index) {
  scf.for %iv = %lb to %ub step %step {
  // expected-error @below {{expected a non-negative distance}}
  } {xegpu.prefetch = #xegpu.prefetch_policy<distance = -1>}
  return
}

// -----

func.func @invalid_subgroup_layout(%lb: index, %ub: index, %step: index) {
  scf.for %iv = %lb to %ub step %step {
  // expected-error @below {{expected a workgroup layout}}
  } {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<inst_data = [8, 16]>>}
  return
}

// -----

func.func @invalid_loop_layout(%lb: index, %ub: index, %step: index) {
  // expected-error @below {{expected the xegpu.prefetch layout on a load_nd, not on the loop}}
  scf.for %iv = %lb to %ub step %step {
  } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 32]>>}
  return
}

// -----

// A load whose own policy asks for a prefetch reports why it cannot get one.
gpu.module @test {
  gpu.func @invalid_too_many_subgroups(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      // expected-error @below {{cannot be prefetched: the prefetch layout does not match the tile or the available subgroups}}
      %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
    }
    gpu.return
  }
}

// -----

gpu.module @test {
  gpu.func @invalid_unknown_subgroup_count(%src: memref<256x1024xf16>, %ub: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      // expected-error @below {{cannot be prefetched: the number of subgroups is unknown without a valid known_block_size on the kernel}}
      %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 32]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
    }
    gpu.return
  }
}

// -----

// The layout fits the kernel's 2 subgroups, but not the 1-subgroup range.
gpu.module @test {
  gpu.func @invalid_sg_id_range_mismatch(%src: memref<256x1024xf16>, %ub: index, %cond: i1) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.if %cond {
      scf.for %k = %c0 to %ub step %c32 {
        // expected-error @below {{cannot be prefetched: the prefetch layout does not match the tile or the available subgroups}}
        %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      }
    } {sg_id_range = #xegpu.range<[0, 1]>}
    gpu.return
  }
}

// -----

gpu.module @test {
  gpu.func @invalid_unrecomputable_offset(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %r = scf.for %k = %c0 to %ub step %c32 iter_args(%x = %c0) -> (index) {
      // expected-error @below {{cannot be prefetched: offsets cannot be recomputed for a later iteration}}
      %v = xegpu.load_nd %desc[0, %x] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %next = arith.muli %x, %c32 : index
      scf.yield %next : index
    }
    gpu.return
  }
}

// -----

// A policy on a load that is not directly in the loop body is ignored with a
// warning, and the attribute is removed.
// CHECK-LABEL: gpu.func @negative_load_not_in_loop_body
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK-NOT:     xegpu.prefetch =
gpu.module @test {
  gpu.func @negative_load_not_in_loop_body(%src: memref<256x1024xf16>, %cond: i1) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      scf.if %cond {
        // expected-warning @below {{xegpu.prefetch is ignored: the load is not directly in the body of an scf.for}}
        %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
        "test.use"(%v) : (vector<32x32xf16>) -> ()
      }
    }
    gpu.return
  }
}
