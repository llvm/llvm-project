// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -split-input-file %s | FileCheck %s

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
// CHECK-NOT:     xegpu.prefetch_distance
gpu.module @test {
  gpu.func @distance_2(%src: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 2 : i64}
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
      %vs = xegpu.load_nd %s_desc[%m, %ks] {xegpu.prefetch_distance = 1 : i64} : !xegpu.tensor_desc<32x16xf16> -> vector<32x16xf16>
      "test.use"(%va, %vs) : (vector<32x32xf16>, vector<32x16xf16>) -> ()
      %ks_next = arith.addi %ks, %sstep : index
      scf.yield %ks_next : index
    } {xegpu.prefetch_distance = 2 : i64}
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
    } {xegpu.prefetch_distance = 3 : i64}
    scf.for %k = %c0 to %c0 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}

// -----

// Guard the first three iterations of a dynamic unsigned loop. The in-loop
// prefetch is not guarded.
// CHECK-LABEL: gpu.func @dynamic_trip_count
// CHECK-SAME:    (%[[SRC:.*]]: memref<256x1024xf16>, %[[M:.*]]: index, %[[LB:.*]]: index, %[[UB:.*]]: index)
// CHECK:         %[[STEP:.*]] = arith.constant 32 : index
// CHECK:         %[[DESC:.*]] = xegpu.create_nd_tdesc %[[SRC]]
// CHECK-NEXT:    %[[PF:.*]] = xegpu.create_nd_tdesc %[[SRC]]
// CHECK-NEXT:    %[[RUN0:.*]] = arith.cmpi ult, %[[LB]], %[[UB]] : index
// CHECK-NEXT:    scf.if %[[RUN0]] {
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF]][%[[M]], %[[LB]]]
// CHECK-NEXT:    }{{$}}
// CHECK-NEXT:    %[[GAP:.*]] = arith.subi %[[UB]], %[[LB]] : index
// CHECK-NEXT:    %[[FITS:.*]] = arith.cmpi ult, %[[STEP]], %[[GAP]] : index
// CHECK-NEXT:    %[[RUN1:.*]] = arith.andi %[[RUN0]], %[[FITS]] : i1
// CHECK-NEXT:    scf.if %[[RUN1]] {
// CHECK-NEXT:      %[[LB1:.*]] = arith.addi %[[LB]], %[[STEP]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF]][%[[M]], %[[LB1]]]
// CHECK-NEXT:    }{{$}}
// CHECK-NEXT:    %[[GAP1:.*]] = arith.subi %[[GAP]], %[[STEP]] : index
// CHECK-NEXT:    %[[FITS1:.*]] = arith.cmpi ult, %[[STEP]], %[[GAP1]] : index
// CHECK-NEXT:    %[[RUN2:.*]] = arith.andi %[[RUN1]], %[[FITS1]] : i1
// CHECK-NEXT:    scf.if %[[RUN2]] {
// CHECK:           %[[C64:.*]] = arith.constant 64 : index
// CHECK-NEXT:      %[[LB2:.*]] = arith.addi %[[LB]], %[[C64]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF]][%[[M]], %[[LB2]]]
// CHECK-NEXT:    }{{$}}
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
    } {xegpu.prefetch_distance = 3 : i64}
    gpu.return
  }
}

// -----

// 127 + 1 wraps to -128 in i8, but the second guard must remain false
// whenever the first is false. The comparison uses the remaining distance.
// CHECK-LABEL: gpu.func @prologue_wrap
// CHECK:         %[[MAX:.*]] = arith.constant 127 : i8
// CHECK:         %[[STEP:.*]] = arith.constant 1 : i8
// CHECK:         %[[RUN0:.*]] = arith.cmpi slt, %[[MAX]], %[[UB:.*]] : i8
// CHECK:         scf.if %[[RUN0]]
// CHECK:         %[[GAP:.*]] = arith.subi %[[UB]], %[[MAX]] : i8
// CHECK-NEXT:    %[[FITS:.*]] = arith.cmpi ult, %[[STEP]], %[[GAP]] : i8
// CHECK-NEXT:    %[[RUN1:.*]] = arith.andi %[[RUN0]], %[[FITS]] : i1
// CHECK-NEXT:    scf.if %[[RUN1]]
// CHECK:         scf.for
// CHECK-NOT:     scf.if
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @prologue_wrap(%src: memref<256x1024xf16>, %ub: i8) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %lb = arith.constant 127 : i8
    %step = arith.constant 1 : i8
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %iv = %lb to %ub step %step : i8 {
      %k = arith.index_cast %iv : i8 to index
      %v = xegpu.load_nd %desc[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 2 : i64}
    gpu.return
  }
}

// -----

// A vector recurrence is not a supported secondary induction variable.
// CHECK-LABEL: gpu.func @vector_recurrence
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @vector_recurrence(%src: memref<256x1024xf16>, %init: vector<2xindex>, %inc: vector<2xindex>) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %r = scf.for %k = %c0 to %c1024 step %c32 iter_args(%p = %init) -> (vector<2xindex>) {
      %m = vector.extract %p[0] : index from vector<2xindex>
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
      %n = arith.addi %p, %inc : vector<2xindex>
      scf.yield %n : vector<2xindex>
    } {xegpu.prefetch_distance = 2 : i64}
    gpu.return
  }
}

// -----

// Guarding the prologue of a nested loop would put a condition inside the
// outer loop, so the prologue is not guarded.
// CHECK-LABEL: gpu.func @nested_dynamic_trip_count
// CHECK-NOT:     scf.if
// CHECK:         scf.for
// CHECK:           xegpu.prefetch_nd
// CHECK-NEXT:      scf.for
// CHECK-NOT:     scf.if
// CHECK:         gpu.return
gpu.module @test {
  gpu.func @nested_dynamic_trip_count(%src: memref<256x1024xf16>, %m: index, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %ub step %c32 {
        %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
        "test.use"(%v) : (vector<32x32xf16>) -> ()
      } {xegpu.prefetch_distance = 1 : i64}
    }
    gpu.return
  }
}

// -----

// The loop's placement puts A's in-loop prefetch at the start of the body, and
// B overrides it to stay right before its load. Both reuse the induction
// variable advanced for the loop-top prefetch.
// CHECK-LABEL: gpu.func @placement
// CHECK-SAME:    (%[[A:.*]]: memref<256x1024xf16>, %[[B:.*]]: memref<256x1024xf16>, %[[M:.*]]: index)
// CHECK:         %[[C32:.*]] = arith.constant 32 : index
// CHECK:         %[[A_DESC:.*]] = xegpu.create_nd_tdesc %[[A]]
// CHECK-NEXT:    %[[B_DESC:.*]] = xegpu.create_nd_tdesc %[[B]]
// CHECK-NEXT:    %[[PF_B:.*]] = xegpu.create_nd_tdesc %[[B]]
// CHECK-NEXT:    %[[PF_A:.*]] = xegpu.create_nd_tdesc %[[A]]
// CHECK:         scf.for %[[K:.*]] =
// CHECK-NEXT:      %[[NEXT:.*]] = arith.addi %[[K]], %[[C32]] : index
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF_A]][%[[M]], %[[NEXT]]]
// CHECK-NEXT:      "test.use"(%[[K]])
// CHECK-NEXT:      xegpu.prefetch_nd %[[PF_B]][%[[M]], %[[NEXT]]]
// CHECK-NEXT:      xegpu.load_nd %[[B_DESC]]
// CHECK-NEXT:      xegpu.load_nd %[[A_DESC]]
// CHECK-NOT:     xegpu.prefetch_placement
gpu.module @test {
  gpu.func @placement(%a: memref<256x1024xf16>, %b: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %a_desc = xegpu.create_nd_tdesc %a : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %b_desc = xegpu.create_nd_tdesc %b : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      "test.use"(%k) : (index) -> ()
      %vb = xegpu.load_nd %b_desc[%m, %k] {xegpu.prefetch_placement = "before_load"} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %va = xegpu.load_nd %a_desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%va, %vb) : (vector<32x32xf16>, vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 1 : i64, xegpu.prefetch_placement = "loop_top"}
    gpu.return
  }
}

// -----

// A per-load distance of 0 disables prefetching for that load, overriding the
// loop's distance. The attribute is still removed.
// CHECK-LABEL: gpu.func @negative_distance_zero
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK-NOT:     xegpu.prefetch_distance
gpu.module @test {
  gpu.func @negative_distance_zero(%src: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] {xegpu.prefetch_distance = 0 : i64} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}

// -----

// The offset depends on an iter_arg that is not an induction variable
// (%x * 32 each iteration), so its value in a later iteration is unknown.
// CHECK-LABEL: gpu.func @negative_non_iv_offset
// CHECK-NOT:     xegpu.prefetch_nd
gpu.module @test {
  gpu.func @negative_non_iv_offset(%src: memref<256x1024xf16>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %r = scf.for %k = %c0 to %c1024 step %c32 iter_args(%x = %c0) -> (index) {
      %v = xegpu.load_nd %desc[%m, %x] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
      %x_next = arith.muli %x, %c32 : index
      scf.yield %x_next : index
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}

// -----

// No 2D block prefetch covers the tile: 8-bit prefetches need 32-byte wide
// blocks, and this tile is 16 bytes wide.
// CHECK-LABEL: gpu.func @negative_tile_too_narrow
// CHECK-NOT:     xegpu.prefetch_nd
gpu.module @test {
  gpu.func @negative_tile_too_narrow(%src: memref<256x1024xi8>, %m: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xi8> -> !xegpu.tensor_desc<32x16xi8>
    scf.for %k = %c0 to %c1024 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x16xi8> -> vector<32x16xi8>
      "test.use"(%v) : (vector<32x16xi8>) -> ()
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}

// -----

// CHECK-LABEL: gpu.func @rank_one
// CHECK-NOT: xegpu.prefetch_nd
// CHECK: gpu.return
gpu.module @test {
  gpu.func @rank_one(%src: memref<1024xf32>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %desc = xegpu.create_nd_tdesc %src : memref<1024xf32> -> !xegpu.tensor_desc<16xf32>
    scf.for %k = %c0 to %ub step %c16 {
      %v = xegpu.load_nd %desc[%k] : !xegpu.tensor_desc<16xf32> -> vector<16xf32>
      "test.use"(%v) : (vector<16xf32>) -> ()
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}
