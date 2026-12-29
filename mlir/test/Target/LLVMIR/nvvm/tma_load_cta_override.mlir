// RUN: mlir-opt --verify-roundtrip %s -o /dev/null
// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s
// RUN: %if has_llc_binary && nvptx-registered-target %{ mlir-translate --mlir-to-llvmir %s | %llc-verify -march=nvptx64 -mcpu=sm_107f -mattr=+ptx94 %}

llvm.func @tma_load_cta_tile_override_addr(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %ch : i64) {
  // CHECK-LABEL: define void @tma_load_cta_tile_override_addr(ptr addrspace(3) %0, ptr %1, ptr addrspace(3) %2, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 %9) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.1d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.2d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.4d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.1d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i64 %9, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 %9, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3, %d4] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] l2_cache_hint = %ch : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3, %d4] l2_cache_hint = %ch : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_load_cta_tile_override_addr_dim_stride(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %ts1 : i16, %ts2 : i16, %ts3 : i16, %ts4 : i16, %lstrd0 : i32, %lstrd1 : i32, %lstrd2 : i32, %lstrd3 : i32, %ustrd : i16, %ch : i64) {
  // CHECK-LABEL: define void @tma_load_cta_tile_override_addr_dim_stride(ptr addrspace(3) %0, ptr %1, ptr addrspace(3) %2, ptr addrspace(1) %3, i32 %4, i16 %5, i16 %6, i16 %7, i16 %8, i16 %9, i32 %10, i32 %11, i32 %12, i32 %13, i16 %14, i64 %15) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.1d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i32 %4, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.stride.2d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i16 %6, i32 %10, i16 %14, i32 %4, i32 %4, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.stride.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i16 %6, i16 %7, i32 %10, i32 %11, i16 %14, i32 %4, i32 %4, i32 %4, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.stride.4d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i16 %6, i16 %7, i16 %8, i32 %10, i32 %11, i32 %12, i16 %14, i32 %4, i32 %4, i32 %4, i32 %4, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.stride.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i16 %6, i16 %7, i16 %8, i16 %9, i32 %10, i32 %11, i32 %12, i32 %13, i16 %14, i32 %4, i32 %4, i32 %4, i32 %4, i32 %4, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.1d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i32 %4, i64 %15, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.stride.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %5, i16 %6, i16 %7, i16 %8, i16 %9, i32 %10, i32 %11, i32 %12, i32 %13, i16 %14, i32 %4, i32 %4, i32 %4, i32 %4, i32 %4, i64 %15, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] tensor_size[%ts0] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] upper_stride[%ustrd] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0] tensor_size[%ts0, %ts1, %ts2] lower_stride[%lstrd0, %lstrd1] upper_stride[%ustrd] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0, %d0] tensor_size[%ts0, %ts1, %ts2, %ts3] lower_stride[%lstrd0, %lstrd1, %lstrd2] upper_stride[%ustrd] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0, %d0, %d0] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] lower_stride[%lstrd0, %lstrd1, %lstrd2, %lstrd3] upper_stride[%ustrd] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] tensor_size[%ts0] l2_cache_hint = %ch : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0, %d0, %d0] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] lower_stride[%lstrd0, %lstrd1, %lstrd2, %lstrd3] upper_stride[%ustrd] l2_cache_hint = %ch : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_load_cta_im2col_override_addr(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %off0 : i16, %off1 : i16, %off2 : i16, %ch : i64) {
  // CHECK-LABEL: define void @tma_load_cta_im2col_override_addr(ptr addrspace(3) %0, ptr %1, ptr addrspace(3) %2, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i16 %9, i16 %10, i16 %11, i64 %12) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.override.addr.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i16 %9, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.override.addr.4d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %9, i16 %10, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.override.addr.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i16 %9, i16 %10, i16 %11, i64 %12, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.override.addr.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i16 %9, i16 %10, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.override.addr.4d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %9, i16 %10, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.override.addr.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i16 %9, i16 %10, i64 %12, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.128.override.addr.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i16 %9, i16 %10, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.128.override.addr.4d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i16 %9, i16 %10, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.128.override.addr.5d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i16 %9, i16 %10, i64 %12, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2] im2col[%off0] mode = im2col : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3] im2col[%off0, %off1] mode = im2col : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3, %d4] im2col[%off0, %off1, %off2] l2_cache_hint = %ch mode = im2col : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2] im2col[%off0, %off1] mode = im2col_w : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3] im2col[%off0, %off1] mode = im2col_w : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3, %d4] im2col[%off0, %off1] l2_cache_hint = %ch mode = im2col_w : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2] im2col[%off0, %off1] mode = im2col_w_128 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3] im2col[%off0, %off1] mode = im2col_w_128 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3, %d4] im2col[%off0, %off1] l2_cache_hint = %ch mode = im2col_w_128 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_load_cta_tile_gather4_override_addr(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %x0 : i32, %y0 : i32, %y1 : i32, %y2 : i32, %y3 : i32, %ch : i64) {
  // CHECK-LABEL: define void @tma_load_cta_tile_gather4_override_addr(ptr addrspace(3) %0, ptr %1, ptr addrspace(3) %2, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 %9) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.gather4.override.addr.2d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.gather4.override.addr.2d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 %9, i1 true, /* flag_valid_pattern=disabled */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%x0, %y0, %y1, %y2, %y3] mode = tile_gather4 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%x0, %y0, %y1, %y2, %y3] l2_cache_hint = %ch mode = tile_gather4 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  llvm.return
}

llvm.func @tma_load_cta_override_validate_pattern(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %off0 : i16, %ts0 : i16, %ts1 : i16, %ts2 : i16, %stride0 : i32, %stride1 : i32, %upper : i16, %ch : i64) {
  // CHECK-LABEL: define void @tma_load_cta_override_validate_pattern(ptr addrspace(3) %0, ptr %1, ptr addrspace(3) %2, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i16 %9, i16 %10, i16 %11, i16 %12, i32 %13, i32 %14, i16 %15, i64 %16) {
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.2d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.override.addr.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i16 %9, i64 %16, i1 true, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.gather4.override.addr.2d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.1d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %10, i32 %4, i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
  // CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.override.addr.dim.stride.3d(ptr addrspace(3) %0, ptr addrspace(3) %2, ptr %1, ptr addrspace(1) %3, i16 %10, i16 %11, i16 %12, i32 %13, i32 %14, i16 %15, i32 %4, i32 %5, i32 %6, i64 %16, i1 true, /* flag_valid_pattern=per_element::ff */ i32 5)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1] validate_pattern = per_16bytes_80000000 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2] im2col[%off0] l2_cache_hint = %ch validate_pattern = per_16bytes_8000 mode = im2col : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2, %d3, %d4] validate_pattern = per_16bytes_8 mode = tile_gather4 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] tensor_size[%ts0] validate_pattern = per_16bytes_80 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d1, %d2] tensor_size[%ts0, %ts1, %ts2] lower_stride[%stride0, %stride1] upper_stride[%upper] l2_cache_hint = %ch validate_pattern = per_element_ff : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>

  llvm.return
}
