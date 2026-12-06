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
  gpu.func @distance_2(%src: memref<256x1024xf16>, %m: index) kernel {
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
  gpu.func @secondary_iv(%a: memref<256x1024xf16>, %s: memref<256x64xf16>, %m: index, %sstep: index) kernel {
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
// prefetches the 2 iterations that execute.
// CHECK-LABEL: gpu.func @trip_count_below_distance
// CHECK-COUNT-2: xegpu.prefetch_nd
// CHECK-NOT:     xegpu.prefetch_nd
// CHECK:         scf.for
gpu.module @test {
  gpu.func @trip_count_below_distance(%src: memref<256x1024xf16>, %m: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c64 step %c32 {
      %v = xegpu.load_nd %desc[%m, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 3 : i64}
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
  gpu.func @negative_distance_zero(%src: memref<256x1024xf16>, %m: index) kernel {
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
  gpu.func @negative_non_iv_offset(%src: memref<256x1024xf16>, %m: index) kernel {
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
  gpu.func @negative_tile_too_narrow(%src: memref<256x1024xi8>, %m: index) kernel {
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
