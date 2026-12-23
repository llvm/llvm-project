// RUN: mlir-opt --verify-roundtrip %s -o /dev/null
// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s
// RUN: %if has_llc_binary && nvptx-registered-target %{ mlir-translate --mlir-to-llvmir %s | %llc-verify -march=nvptx64 -mcpu=sm_107f -mattr=+ptx94 %}

llvm.func @applypriority_async_bulk_tensor_tile(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_tile(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.1d(ptr %[[TMA_DESC]], i32 %[[D0]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.2d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.3d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.4d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.5d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0] : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1] : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] mode = tile : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3] : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3, %d4] : !llvm.ptr
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_im2col(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %off0 : i16, %off1 : i16, %off2 : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_im2col(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]], i16 %[[OFF0:[0-9]+]], i16 %[[OFF1:[0-9]+]], i16 %[[OFF2:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.3d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i16 %[[OFF0]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.4d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i16 %[[OFF0]], i16 %[[OFF1]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.5d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], i16 %[[OFF0]], i16 %[[OFF1]], i16 %[[OFF2]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] im2col[%off0] mode = im2col : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3] im2col[%off0, %off1] mode = im2col evict_priority = evict_normal : !llvm.ptr
  // The `oilist` clauses are order independent.
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3, %d4] evict_priority = evict_normal im2col[%off0, %off1, %off2] mode = im2col : !llvm.ptr
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_im2col_w(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %w_halo : i16, %w_offset : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_im2col_w(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]], i16 %[[W_HALO:[0-9]+]], i16 %[[W_OFFSET:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.3d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.4d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.5d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] im2col[%w_halo, %w_offset] mode = im2col_w : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3] im2col[%w_halo, %w_offset] mode = im2col_w : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3, %d4] im2col[%w_halo, %w_offset] mode = im2col_w : !llvm.ptr
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_im2col_w_128(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %w_halo : i16, %w_offset : i16) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_im2col_w_128(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], i32 %[[D0:[0-9]+]], i32 %[[D1:[0-9]+]], i32 %[[D2:[0-9]+]], i32 %[[D3:[0-9]+]], i32 %[[D4:[0-9]+]], i16 %[[W_HALO:[0-9]+]], i16 %[[W_OFFSET:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.128.3d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.128.4d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.im2col.w.128.5d(ptr %[[TMA_DESC]], i32 %[[D0]], i32 %[[D1]], i32 %[[D2]], i32 %[[D3]], i32 %[[D4]], i16 %[[W_HALO]], i16 %[[W_OFFSET]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] im2col[%w_halo, %w_offset] mode = im2col_w_128 : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3] im2col[%w_halo, %w_offset] mode = im2col_w_128 : !llvm.ptr
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3, %d4] im2col[%w_halo, %w_offset] mode = im2col_w_128 : !llvm.ptr
  llvm.return
}

llvm.func @applypriority_async_bulk_tensor_tile_gather4(%tma_desc : !llvm.ptr, %x0 : i32, %y0 : i32, %y1 : i32, %y2 : i32, %y3 : i32) {
  // CHECK-LABEL: define void @applypriority_async_bulk_tensor_tile_gather4(
  // CHECK-SAME: ptr %[[TMA_DESC:[0-9]+]], i32 %[[X0:[0-9]+]], i32 %[[Y0:[0-9]+]], i32 %[[Y1:[0-9]+]], i32 %[[Y2:[0-9]+]], i32 %[[Y3:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.tensor.evict.priority.tile.gather4.2d(ptr %[[TMA_DESC]], i32 %[[X0]], i32 %[[Y0]], i32 %[[Y1]], i32 %[[Y2]], i32 %[[Y3]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%x0, %y0, %y1, %y2, %y3] mode = tile_gather4 : !llvm.ptr
  llvm.return
}
