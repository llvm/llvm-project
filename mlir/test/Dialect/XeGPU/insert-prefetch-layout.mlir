// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -xegpu-propagate-layout='layout-kind=subgroup' %s | FileCheck %s

// The load can inherit the store's layout, but a fresh prefetch would need a
// subgroup count of its own. Leave this kernel compilable without one.
// CHECK-LABEL: gpu.func @unknown_block_size
// CHECK-NOT: xegpu.prefetch_nd
// CHECK: xegpu.load_nd {{.*}} -> vector<32x32xf16>
// CHECK-NOT: xegpu.prefetch_nd
// CHECK: gpu.return
gpu.module @test {
  gpu.func @unknown_block_size(%src: memref<256x1024xf16>, %dst: memref<256x1024xf16>, %ub: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %a = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %b = xegpu.create_nd_tdesc %dst : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %a[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      xegpu.store_nd %v, %b[0, %k] <{layout = #xegpu.layout<sg_layout = [1, 2], sg_data = [32, 16]>}> : vector<32x32xf16>, !xegpu.tensor_desc<32x32xf16>
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}