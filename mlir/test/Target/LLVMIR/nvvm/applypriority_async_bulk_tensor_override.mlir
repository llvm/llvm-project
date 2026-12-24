// RUN: mlir-opt --verify-roundtrip %s -o /dev/null
// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s
// RUN: %if has_llc_binary && nvptx-registered-target %{ mlir-translate --mlir-to-llvmir %s | %llc-verify -march=nvptx64 -mcpu=sm_107f -mattr=+ptx94 %}

llvm.func @applypriority_async_bulk_tensor_override_tile(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_tile(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.1d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.2d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.3d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.4d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.5d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0] : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2] mode = tile : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3] : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3, %d4] evict_priority = evict_normal : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_override_im2col(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %off0 : i16, %off1 : i16, %off2 : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_im2col(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]], i16 %[[OFF0:[0-9]+]], i16 %[[OFF1:[0-9]+]], i16 %[[OFF2:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.override.addr.3d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i16 %[[OFF0]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.override.addr.4d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i16 %[[OFF0]], i16 %[[OFF1]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.override.addr.5d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], i16 %[[OFF0]], i16 %[[OFF1]], i16 %[[OFF2]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2] im2col[%off0] mode = im2col : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3] im2col[%off0, %off1] mode = im2col : !llvm.ptr, !llvm.ptr<1>
  // The `oilist` clauses are order independent.
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3, %d4] mode = im2col im2col[%off0, %off1, %off2] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_override_im2col_w(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %w_halo : i16, %w_offset : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_im2col_w(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]], i16 %[[W_HALO:[0-9]+]], i16 %[[W_OFFSET:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.override.addr.3d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.override.addr.4d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.override.addr.5d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2] im2col[%w_halo, %w_offset] mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3] im2col[%w_halo, %w_offset] mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3, %d4] im2col[%w_halo, %w_offset] mode = im2col_w : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_override_im2col_w_128(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %w_halo : i16, %w_offset : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_im2col_w_128(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]], i16 %[[W_HALO:[0-9]+]], i16 %[[W_OFFSET:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.128.override.addr.3d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.128.override.addr.4d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.128.override.addr.5d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2] im2col[%w_halo, %w_offset] mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3] im2col[%w_halo, %w_offset] mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3, %d4] im2col[%w_halo, %w_offset] mode = im2col_w_128 : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_override_tile_gather4(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %x0 : i32, %y0 : i32, %y1 : i32, %y2 : i32, %y3 : i32) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_tile_gather4(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i32 %[[X0:[0-9]+]], i32 %[[Y0:[0-9]+]], i32 %[[Y1:[0-9]+]], i32 %[[Y2:[0-9]+]], i32 %[[Y3:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.gather4.override.addr.2d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i32 %[[X0]], i32 %[[Y0]], i32 %[[Y1]], i32 %[[Y2]], i32 %[[Y3]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%x0, %y0, %y1, %y2, %y3] mode = tile_gather4 : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_override_tile_dim(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %ts0 : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_tile_dim(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i16 %[[TS0:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.dim.1d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i16 %[[TS0]], i32 0, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %c0 = llvm.mlir.constant(0 : i32) : i32
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%c0] tensor_size[%ts0] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_override_tile_dim_stride(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %ts0 : i16, %ts1 : i16, %ts2 : i16, %ts3 : i16, %ts4 : i16, %lstrd0 : i32, %lstrd1 : i32, %lstrd2 : i32, %lstrd3 : i32, %ustrd : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_override_tile_dim_stride(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], ptr addrspace(1) %[[OVERRIDE_ADDR:[0-9]+]], i16 %[[TS0:[0-9]+]], i16 %[[TS1:[0-9]+]], i16 %[[TS2:[0-9]+]], i16 %[[TS3:[0-9]+]], i16 %[[TS4:[0-9]+]], i32 %[[LSTRD0:[0-9]+]], i32 %[[LSTRD1:[0-9]+]], i32 %[[LSTRD2:[0-9]+]], i32 %[[LSTRD3:[0-9]+]], i16 %[[USTRD:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.dim.stride.2d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i16 %[[TS0]], i16 %[[TS1]], i32 %[[LSTRD0]], i16 %[[USTRD]], i32 0, i32 0, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.dim.stride.3d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i16 %[[TS0]], i16 %[[TS1]], i16 %[[TS2]], i32 %[[LSTRD0]], i32 %[[LSTRD1]], i16 %[[USTRD]], i32 0, i32 0, i32 0, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.dim.stride.4d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i16 %[[TS0]], i16 %[[TS1]], i16 %[[TS2]], i16 %[[TS3]], i32 %[[LSTRD0]], i32 %[[LSTRD1]], i32 %[[LSTRD2]], i16 %[[USTRD]], i32 0, i32 0, i32 0, i32 0, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.override.addr.dim.stride.5d(ptr %[[TMA_DESC]], ptr addrspace(1) %[[OVERRIDE_ADDR]], i16 %[[TS0]], i16 %[[TS1]], i16 %[[TS2]], i16 %[[TS3]], i16 %[[TS4]], i32 %[[LSTRD0]], i32 %[[LSTRD1]], i32 %[[LSTRD2]], i32 %[[LSTRD3]], i16 %[[USTRD]], i32 0, i32 0, i32 0, i32 0, i32 0, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %c0 = llvm.mlir.constant(0 : i32) : i32
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%c0, %c0] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%c0, %c0, %c0] tensor_size[%ts0, %ts1, %ts2] lower_stride[%lstrd0, %lstrd1] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%c0, %c0, %c0, %c0] tensor_size[%ts0, %ts1, %ts2, %ts3] lower_stride[%lstrd0, %lstrd1, %lstrd2] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%c0, %c0, %c0, %c0, %c0] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] lower_stride[%lstrd0, %lstrd1, %lstrd2, %lstrd3] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}
