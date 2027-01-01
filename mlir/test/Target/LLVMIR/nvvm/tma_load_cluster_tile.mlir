// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

llvm.func @tma_load_1d_all_tile(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %ctamask: i16, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_1d_all_tile(ptr %0, ptr addrspace(7) %1, ptr addrspace(3) %2, i32 %3, i16 %4, i64 %5) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 0, i64 %5, i1 false, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 %4, i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 %4, i64 %5, i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 0, i64 %5, i1 false, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 %4, i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 %4, i64 %5, i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 0, i64 %5, i1 false, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 %4, i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i16 %4, i64 %5, i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0]  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0]  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0]  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16

  llvm.return
}

llvm.func @tma_load_2d_all_tile(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %ctamask: i16, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_2d_all_tile(ptr %0, ptr addrspace(7) %1, ptr addrspace(3) %2, i32 %3, i32 %4, i16 %5, i64 %6) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 0, i64 %6, i1 false, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 %5, i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 %5, i64 %6, i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 0, i64 %6, i1 false, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 %5, i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 %5, i64 %6, i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 0, i64 %6, i1 false, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 %5, i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i16 %5, i64 %6, i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1]  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1]  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1]  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16

  llvm.return
}

llvm.func @tma_load_3d_all_tile(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %ctamask: i16, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_3d_all_tile(ptr %0, ptr addrspace(7) %1, ptr addrspace(3) %2, i32 %3, i32 %4, i32 %5, i16 %6, i64 %7) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 0, i64 %7, i1 false, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 %6, i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 %6, i64 %7, i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 0, i64 %7, i1 false, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 %6, i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 %6, i64 %7, i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 0, i64 %7, i1 false, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 %6, i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i16 %6, i64 %7, i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2]  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2]  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2]  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16

  llvm.return
}

llvm.func @tma_load_4d_all_tile(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %crd3: i32, %ctamask: i16, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_4d_all_tile(ptr %0, ptr addrspace(7) %1, ptr addrspace(3) %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 %8) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 0, i64 %8, i1 false, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 %8, i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 0, i64 %8, i1 false, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 %8, i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 0, i64 %8, i1 false, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i64 %8, i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3]  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3]  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3]  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16

  llvm.return
}

llvm.func @tma_load_5d_all(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %crd3: i32, %crd4: i32, %ctamask: i16, %cache: i64) {
  // CHECK-LABEL: define void @tma_load_5d_all(ptr %0, ptr addrspace(7) %1, ptr addrspace(3) %2, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 %9, i1 false, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9, i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 %9, i1 false, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9, i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 %9, i1 false, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9, i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] l2_cache_hint = %cache : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask l2_cache_hint = %cache : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4]  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] l2_cache_hint = %cache  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask l2_cache_hint = %cache  mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4]  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] l2_cache_hint = %cache  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask l2_cache_hint = %cache  mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  llvm.return
}

llvm.func @tma_load_2d_tile_gather4(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %row0: i32, %col0: i32, %col1: i32, %col2: i32, %col3: i32, %ctamask: i16, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_2d_tile_gather4(ptr %0, ptr addrspace(7) %1, ptr addrspace(3) %2, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 %9, i1 false, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9, i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 %9, i1 false, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9, i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 0, i64 %9, i1 false, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %1, ptr addrspace(3) %2, ptr %0, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %8, i64 %9, i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3]  mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask  mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] l2_cache_hint = %cacheHint  mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3]  mode = tile_gather4 group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask  mode = tile_gather4 group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] l2_cache_hint = %cacheHint  mode = tile_gather4 group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile_gather4 group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3]  mode = tile_gather4 group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask  mode = tile_gather4 group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] l2_cache_hint = %cacheHint  mode = tile_gather4 group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask l2_cache_hint = %cacheHint  mode = tile_gather4 group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16

  llvm.return
}

llvm.func @tma_load_1d_all_tile_mc32(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %ctamask: i32, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_1d_all_tile_mc32(
  // CHECK-SAME: ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[ARG3:[0-9]+]], i32 %[[ARG4:[0-9]+]], i64 %[[ARG5:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i64 %[[ARG5]], i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i64 %[[ARG5]], i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i64 %[[ARG5]], i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask mode = tile : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32

  llvm.return
}

llvm.func @tma_load_2d_all_tile_mc32(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %ctamask: i32, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_2d_all_tile_mc32(
  // CHECK-SAME: ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[ARG3:[0-9]+]], i32 %[[ARG4:[0-9]+]], i32 %[[ARG5:[0-9]+]], i64 %[[ARG6:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i64 %[[ARG6]], i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i64 %[[ARG6]], i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i64 %[[ARG6]], i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask mode = tile : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32

  llvm.return
}

llvm.func @tma_load_3d_all_tile_mc32(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %ctamask: i32, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_3d_all_tile_mc32(
  // CHECK-SAME: ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[ARG3:[0-9]+]], i32 %[[ARG4:[0-9]+]], i32 %[[ARG5:[0-9]+]], i32 %[[ARG6:[0-9]+]], i64 %[[ARG7:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i64 %[[ARG7]], i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i64 %[[ARG7]], i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i64 %[[ARG7]], i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask mode = tile : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32

  llvm.return
}

llvm.func @tma_load_4d_all_tile_mc32(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %crd3: i32, %ctamask: i32, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_4d_all_tile_mc32(
  // CHECK-SAME: ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[ARG3:[0-9]+]], i32 %[[ARG4:[0-9]+]], i32 %[[ARG5:[0-9]+]], i32 %[[ARG6:[0-9]+]], i32 %[[ARG7:[0-9]+]], i64 %[[ARG8:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i64 %[[ARG8]], i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i64 %[[ARG8]], i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i64 %[[ARG8]], i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask mode = tile : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32

  llvm.return
}

llvm.func @tma_load_5d_all_mc32(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %crd3: i32, %crd4: i32, %ctamask: i32, %cache: i64) {
  // CHECK-LABEL: define void @tma_load_5d_all_mc32(
  // CHECK-SAME: ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[ARG3:[0-9]+]], i32 %[[ARG4:[0-9]+]], i32 %[[ARG5:[0-9]+]], i32 %[[ARG6:[0-9]+]], i32 %[[ARG7:[0-9]+]], i32 %[[ARG8:[0-9]+]], i64 %[[ARG9:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 %[[ARG9]], i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 %[[ARG9]], i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 %[[ARG9]], i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask l2_cache_hint = %cache : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask l2_cache_hint = %cache mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] multicast_mask = %ctamask l2_cache_hint = %cache mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  llvm.return
}

llvm.func @tma_load_2d_tile_gather4_mc32(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %row0: i32, %col0: i32, %col1: i32, %col2: i32, %col3: i32, %ctamask: i32, %cacheHint: i64) {
  // CHECK-LABEL: define void @tma_load_2d_tile_gather4_mc32(
  // CHECK-SAME: ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[ARG3:[0-9]+]], i32 %[[ARG4:[0-9]+]], i32 %[[ARG5:[0-9]+]], i32 %[[ARG6:[0-9]+]], i32 %[[ARG7:[0-9]+]], i32 %[[ARG8:[0-9]+]], i64 %[[ARG9:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 0, i1 true, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 %[[ARG9]], i1 true, i1 true, i32 0, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 0, i1 true, i1 false, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 %[[ARG9]], i1 true, i1 true, i32 1, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 0, i1 true, i1 false, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i32(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[ARG3]], i32 %[[ARG4]], i32 %[[ARG5]], i32 %[[ARG6]], i32 %[[ARG7]], i32 %[[ARG8]], i64 %[[ARG9]], i1 true, i1 true, i32 2, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask mode = tile_gather4 group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile_gather4 group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i32

  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask mode = tile_gather4 group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%row0, %col0, %col1, %col2, %col3] multicast_mask = %ctamask l2_cache_hint = %cacheHint mode = tile_gather4 group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i32

  llvm.return
}
