// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -xegpu-propagate-layout='layout-kind=subgroup' %s | FileCheck %s
// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -xegpu-propagate-layout='layout-kind=subgroup' -xegpu-wg-to-sg-distribute -xegpu-propagate-layout='layout-kind=inst' -xegpu-blocking %s | FileCheck %s --check-prefix=BLOCK

// The policy layout survives layout propagation, which does not overwrite it
// with the store's layout, and sets the subgroup and instruction tiles of the
// prefetches.
// CHECK-LABEL: gpu.func @policy_layout
// CHECK-COUNT-2: xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]>
// BLOCK-LABEL: gpu.func @policy_layout
// BLOCK-COUNT-2: xegpu.create_nd_tdesc
// BLOCK:         %[[PF:[^ ]+]] = xegpu.create_nd_tdesc {{.*}} -> !xegpu.tensor_desc<8x16xf16
// BLOCK-COUNT-4: xegpu.prefetch_nd %[[PF]]
// BLOCK:         scf.for
// BLOCK-COUNT-4:   xegpu.prefetch_nd %[[PF]]
// BLOCK:           xegpu.load_nd
gpu.module @test {
  gpu.func @policy_layout(%src: memref<256x1024xf16>, %dst: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %a = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %b = xegpu.create_nd_tdesc %dst : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %a[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      xegpu.store_nd %v, %b[0, %k] <{layout = #xegpu.layout<sg_layout = [1, 2], sg_data = [32, 16]>}> : vector<32x32xf16>, !xegpu.tensor_desc<32x32xf16>
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }

  // A policy layout over 2 of the 4 subgroups survives the guard that the pass
  // adds: only subgroups 0 and 1 issue the prefetch tiles.
  // CHECK-LABEL: gpu.func @policy_layout_subset
  // CHECK:         scf.if
  // CHECK-NEXT:      xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]>
  // BLOCK-LABEL: gpu.func @policy_layout_subset
  // BLOCK:         scf.if
  // BLOCK-COUNT-4:   xegpu.prefetch_nd {{.*}} : !xegpu.tensor_desc<8x16xf16
  // BLOCK-NEXT:    } {sg_id_range = #xegpu.range<[0 : i64, 2 : i64]>}
  // BLOCK:         scf.for
  // BLOCK:           scf.if
  // BLOCK-COUNT-4:     xegpu.prefetch_nd {{.*}} : !xegpu.tensor_desc<8x16xf16
  // BLOCK-NEXT:      } {sg_id_range = #xegpu.range<[0 : i64, 2 : i64]>}
  gpu.func @policy_layout_subset(%src: memref<256x1024xf16>, %dst: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 64, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %a = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %b = xegpu.create_nd_tdesc %dst : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %a[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      xegpu.store_nd %v, %b[0, %k] <{layout = #xegpu.layout<sg_layout = [4, 1], sg_data = [8, 32]>}> : vector<32x32xf16>, !xegpu.tensor_desc<32x32xf16>
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}
