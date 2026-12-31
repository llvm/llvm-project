// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

llvm.func @tma_prefetch_override_tile_addr(%tma_desc : !llvm.ptr, %ov : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %ch : i64) {
  // CHECK-LABEL: define void @tma_prefetch_override_tile_addr(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i64 %7) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.1d(ptr %0, ptr addrspace(1) %1, i32 %2, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.2d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.1d(ptr %0, ptr addrspace(1) %1, i32 %2, i64 %7, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.2d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i64 %7, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i64 %7, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i64 %7, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i64 %7, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.1d(ptr %0, ptr addrspace(1) %1, i32 %2, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.2d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }

  // without cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] : !llvm.ptr, !llvm.ptr<1>

  // with cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>

  // with evict priority
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_prefetch_override_im2col_addr(%tma_desc : !llvm.ptr, %ov : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %o0 : i16, %o1 : i16, %o2 : i16, %ch : i64) {
  // CHECK-LABEL: define void @tma_prefetch_override_im2col_addr(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i16 %9, i64 %10) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i16 %9, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i64 %10, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, i64 %10, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i16 %9, i64 %10, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i16 %9, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }

  // without cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0] mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1, %o2] mode = im2col : !llvm.ptr, !llvm.ptr<1>

  // with cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0] l2_cache_hint = %ch mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1, %o2] l2_cache_hint = %ch mode = im2col : !llvm.ptr, !llvm.ptr<1>

  // with evict priority
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0] evict_priority = evict_last mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] evict_priority = evict_last mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1, %o2] evict_priority = evict_last mode = im2col : !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_prefetch_override_im2col_w_addr(%tma_desc : !llvm.ptr, %ov : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %o0 : i16, %o1 : i16, %ch : i64) {
  // CHECK-LABEL: define void @tma_prefetch_override_im2col_w_addr(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i64 %9) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i16 %8, i64 %9, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, i64 %9, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i64 %9, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.w.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.w.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.w.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }

  // without cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0, %o1] mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1] mode = im2col_w : !llvm.ptr, !llvm.ptr<1>

  // with cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col_w : !llvm.ptr, !llvm.ptr<1>

  // with evict priority
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0, %o1] evict_priority = evict_last mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] evict_priority = evict_last mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1] evict_priority = evict_last mode = im2col_w : !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_prefetch_override_im2col_w_128_addr(%tma_desc : !llvm.ptr, %ov : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %o0 : i16, %o1 : i16, %ch : i64) {
  // CHECK-LABEL: define void @tma_prefetch_override_im2col_w_128_addr(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i64 %9) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.128.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.128.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.128.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.128.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i16 %8, i64 %9, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.128.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, i64 %9, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.im2col.w.128.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, i64 %9, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.w.128.override.addr.3d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.w.128.override.addr.4d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.im2col.w.128.override.addr.5d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i16 %7, i16 %8, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }

  // without cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0, %o1] mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1] mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>

  // with cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1] l2_cache_hint = %ch mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>

  // with evict priority
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2] im2col[%o0, %o1] evict_priority = evict_last mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3] im2col[%o0, %o1] evict_priority = evict_last mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1, %d2, %d3, %d4] im2col[%o0, %o1] evict_priority = evict_last mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_prefetch_override_tile_gather4_addr(%tma_desc : !llvm.ptr, %ov : !llvm.ptr<1>, %x0 : i32, %y1 : i32, %y2 : i32, %y3 : i32, %y4 : i32, %ch : i64) {
  // CHECK-LABEL: define void @tma_prefetch_override_tile_gather4_addr(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i64 %7) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.gather4.override.addr.2d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.gather4.override.addr.2d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i64 %7, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.gather4.override.addr.2d(ptr %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }

  // without cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%x0, %y1, %y2, %y3, %y4] mode = tile_gather4 : !llvm.ptr, !llvm.ptr<1>

  // with cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%x0, %y1, %y2, %y3, %y4] l2_cache_hint = %ch mode = tile_gather4 : !llvm.ptr, !llvm.ptr<1>

  // with evict priority
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%x0, %y1, %y2, %y3, %y4] evict_priority = evict_last mode = tile_gather4 : !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_prefetch_override_tile_dim_stride(%tma_desc : !llvm.ptr, %ov : !llvm.ptr<1>, %ts0 : i16, %ts1 : i16, %ts2 : i16, %ts3 : i16, %ts4 : i16, %ls0 : i32, %ls1 : i32, %ls2 : i32, %ls3 : i32, %us : i16, %d0 : i32, %d1 : i32, %ch : i64) {
  // CHECK-LABEL: define void @tma_prefetch_override_tile_dim_stride(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i16 %6, i32 %7, i32 %8, i32 %9, i32 %10, i16 %11, i32 %12, i32 %13, i64 %14) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.1d(ptr %0, ptr addrspace(1) %1, i16 %2, i32 0, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.2d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i32 %7, i16 %11, i32 0, i32 0, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.3d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i32 %7, i32 %8, i16 %11, i32 0, i32 0, i32 0, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.4d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i32 %7, i32 %8, i32 %9, i16 %11, i32 0, i32 0, i32 0, i32 0, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.5d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i16 %6, i32 %7, i32 %8, i32 %9, i32 %10, i16 %11, i32 0, i32 0, i32 0, i32 0, i32 0, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.1d(ptr %0, ptr addrspace(1) %1, i16 %2, i32 0, i64 %14, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.2d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i32 %7, i16 %11, i32 0, i32 0, i64 %14, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.3d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i32 %7, i32 %8, i16 %11, i32 0, i32 0, i32 0, i64 %14, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.4d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i32 %7, i32 %8, i32 %9, i16 %11, i32 0, i32 0, i32 0, i32 0, i64 %14, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.5d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i16 %6, i32 %7, i32 %8, i32 %9, i32 %10, i16 %11, i32 0, i32 0, i32 0, i32 0, i32 0, i64 %14, /* flag_cache_hint= */ i1 true)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.dim.1d(ptr %0, ptr addrspace(1) %1, i16 %2, i32 0, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.dim.stride.2d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i32 %7, i16 %11, i32 0, i32 0, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.dim.stride.3d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i32 %7, i32 %8, i16 %11, i32 0, i32 0, i32 0, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.dim.stride.4d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i32 %7, i32 %8, i32 %9, i16 %11, i32 0, i32 0, i32 0, i32 0, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.evict.priority.tile.override.addr.dim.stride.5d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i16 %4, i16 %5, i16 %6, i32 %7, i32 %8, i32 %9, i32 %10, i16 %11, i32 0, i32 0, i32 0, i32 0, i32 0, /* evict_policy=L2::evict_last */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.override.addr.dim.stride.2d(ptr %0, ptr addrspace(1) %1, i16 %2, i16 %3, i32 %7, i16 %11, i32 %12, i32 %13, i64 0, /* flag_cache_hint= */ i1 false)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %z0 = llvm.mlir.constant(0 : i32) : i32
  %z1 = llvm.mlir.constant(0 : i32) : i32
  %z2 = llvm.mlir.constant(0 : i32) : i32
  %z3 = llvm.mlir.constant(0 : i32) : i32
  %z4 = llvm.mlir.constant(0 : i32) : i32

  // without cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0] tensor_size[%ts0] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1] tensor_size[%ts0, %ts1] lower_stride[%ls0] upper_stride[%us] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2] tensor_size[%ts0, %ts1, %ts2] lower_stride[%ls0, %ls1] upper_stride[%us] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2, %z3] tensor_size[%ts0, %ts1, %ts2, %ts3] lower_stride[%ls0, %ls1, %ls2] upper_stride[%us] : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2, %z3, %z4] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] lower_stride[%ls0, %ls1, %ls2, %ls3] upper_stride[%us] : !llvm.ptr, !llvm.ptr<1>

  // with cache hint
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0] tensor_size[%ts0] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1] tensor_size[%ts0, %ts1] lower_stride[%ls0] upper_stride[%us] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2] tensor_size[%ts0, %ts1, %ts2] lower_stride[%ls0, %ls1] upper_stride[%us] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2, %z3] tensor_size[%ts0, %ts1, %ts2, %ts3] lower_stride[%ls0, %ls1, %ls2] upper_stride[%us] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2, %z3, %z4] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] lower_stride[%ls0, %ls1, %ls2, %ls3] upper_stride[%us] l2_cache_hint = %ch : !llvm.ptr, !llvm.ptr<1>

  // with evict priority
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0] tensor_size[%ts0] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1] tensor_size[%ts0, %ts1] lower_stride[%ls0] upper_stride[%us] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2] tensor_size[%ts0, %ts1, %ts2] lower_stride[%ls0, %ls1] upper_stride[%us] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2, %z3] tensor_size[%ts0, %ts1, %ts2, %ts3] lower_stride[%ls0, %ls1, %ls2] upper_stride[%us] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%z0, %z1, %z2, %z3, %z4] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] lower_stride[%ls0, %ls1, %ls2, %ls3] upper_stride[%us] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>

  // dynamic coordinates
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %ov, box[%d0, %d1] tensor_size[%ts0, %ts1] lower_stride[%ls0] upper_stride[%us] : !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

