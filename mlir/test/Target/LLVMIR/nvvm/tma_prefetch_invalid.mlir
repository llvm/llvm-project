// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

llvm.func @tma_prefetch_0d(%tma_desc : !llvm.ptr, %d0 : i32, %ch : i64) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[] : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_2d_im2col(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %off0 : i16, %ch : i64) {
  // expected-error @below {{to use im2col mode, the tensor has to be at least 3-dimensional}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0, %d1] im2col[%off0] l2_cache_hint = %ch  mode = im2col : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_5d_im2col(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %off0 : i16, %off1 : i16, %off2 : i16, %ch : i64) {
  // expected-error @below {{im2col offsets expected 3 (provided 2)}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0, %d1, %d2, %d3, %d4] im2col[%off0, %off1]  mode = im2col : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_3d_im2col_w(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 2 (provided 1)}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0, %d1, %d2] im2col[%off0]  mode = im2col_w : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_4d_im2col_w_128(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 2 (provided 1)}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0, %d1, %d2, %d3] im2col[%off0]  mode = im2col_w_128 : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_gather4_3d(%tma_desc : !llvm.ptr, %d0 : i32) {
  // expected-error @below {{Gather4 mode expects 5 coordinates}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0]  mode = tile_gather4 : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_gather4_2d(%tma_desc : !llvm.ptr, %x0 : i32, %y1 : i32, %y2 : i32, %y3 : i32, %y4 : i32, %off0 : i16, %ch : i64) {
  // expected-error @below {{im2col offsets expected 0 (provided 1)}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%x0, %y1, %y2, %y3, %y4] im2col[%off0] l2_cache_hint = %ch  mode = tile_gather4 : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_bulk_evict_hint(%src : !llvm.ptr<1>, %size : i32, %ch : i64) {
  // expected-error @below {{Cache eviction priority and cache hint are mutually exclusive}}
  nvvm.cp.async.bulk.prefetch %src, %size l2_cache_hint = %ch evict_priority = evict_last : !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_tensor_evict_hint(%tma_desc : !llvm.ptr, %d0 : i32, %ch : i64) {
  // expected-error @below {{Cache eviction priority and cache hint are mutually exclusive}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0] l2_cache_hint = %ch evict_priority = evict_last : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_override_evict_hint(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %ch : i64) {
  // expected-error @below {{Cache eviction priority and cache hint are mutually exclusive}}
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %override_addr, box[%d0] l2_cache_hint = %ch evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_bulk_evict_normal(%src : !llvm.ptr<1>, %size : i32) {
  // expected-error @below {{TMA eviction priority must be evict_last}}
  nvvm.cp.async.bulk.prefetch %src, %size evict_priority = evict_normal : !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_tensor_evict_normal(%tma_desc : !llvm.ptr, %d0 : i32) {
  // expected-error @below {{TMA eviction priority must be evict_last}}
  nvvm.cp.async.bulk.tensor.prefetch %tma_desc, box[%d0] evict_priority = evict_normal : !llvm.ptr
  llvm.return
}

// -----

llvm.func @tma_prefetch_override_evict_normal(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{TMA eviction priority must be evict_last}}
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %override_addr, box[%d0] evict_priority = evict_normal : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_override_0d(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %override_addr, box[] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_override_size_mismatch(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %s0 : i16) {
  // expected-error @below {{Expected coordinates size to be equal to tensor size}}
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %override_addr, box[%d0, %d1, %d2] tensor_size[%s0] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_override_size_no_strides(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %s0 : i16, %s1 : i16) {
  // expected-error @below {{Expected lower_stride and upper_stride when overriding multiple tensor dimensions}}
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %override_addr, box[%d0, %d1] tensor_size[%s0, %s1] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_prefetch_override_bad_addr(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr, %d0 : i32) {
  // expected-error @below {{operand #1 must be LLVM pointer in address space 1}}
  nvvm.cp.async.bulk.tensor.prefetch.override %tma_desc, %override_addr, box[%d0] : !llvm.ptr, !llvm.ptr
  llvm.return
}

