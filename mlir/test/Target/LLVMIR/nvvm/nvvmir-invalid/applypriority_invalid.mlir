// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// -----

llvm.func @applypriority_bulk_evict_priority(%src : !llvm.ptr<1>, %size : i32) {
  // expected-error @below {{'nvvm.applypriority.async.bulk' op attribute 'evictPriority' failed to satisfy constraint: NVVM Cache Eviction Priority whose value is one of {evict_normal}}}
  nvvm.applypriority.async.bulk %src, %size evict_priority = evict_last
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_evict_priority(%tma_desc : !llvm.ptr, %d0 : i32) {
  // expected-error @below {{'nvvm.applypriority.async.bulk.tensor' op attribute 'evictPriority' failed to satisfy constraint: NVVM Cache Eviction Priority whose value is one of {evict_normal}}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0] evict_priority = evict_last : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_evict_priority(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{'nvvm.applypriority.async.bulk.tensor.override' op attribute 'evictPriority' failed to satisfy constraint: NVVM Cache Eviction Priority whose value is one of {evict_normal}}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0] evict_priority = evict_last : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_no_coordinates(%tma_desc : !llvm.ptr) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[] : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_six_coordinates(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %d5 : i32) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3, %d4, %d5] : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_no_coordinates(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_six_coordinates(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32, %d4 : i32, %d5 : i32) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3, %d4, %d5] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_im2col_two_coordinates(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32) {
  // expected-error @below {{to use im2col mode, the tensor has to be at least 3-dimensional}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1] mode = im2col : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_im2col_missing_offsets(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32) {
  // expected-error @below {{im2col offsets expected 1 (provided 0)}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] mode = im2col : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_im2col_excess_offsets(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %off0 : i16, %off1 : i16) {
  // expected-error @below {{im2col offsets expected 1 (provided 2)}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] im2col[%off0, %off1] mode = im2col : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_im2col_missing_offsets(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32) {
  // expected-error @below {{im2col offsets expected 1 (provided 0)}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2] mode = im2col : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_im2col_w_one_offset(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 2 (provided 1)}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] im2col[%off0] mode = im2col_w : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_im2col_w_128_three_offsets(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %off0 : i16, %off1 : i16, %off2 : i16) {
  // expected-error @below {{im2col offsets expected 2 (provided 3)}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2] im2col[%off0, %off1, %off2] mode = im2col_w_128 : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_tile_with_offsets(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 0 (provided 1)}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1] im2col[%off0] : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_gather4_with_offsets(%tma_desc : !llvm.ptr, %x0 : i32, %y0 : i32, %y1 : i32, %y2 : i32, %y3 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 0 (provided 1)}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%x0, %y0, %y1, %y2, %y3] im2col[%off0] mode = tile_gather4 : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_gather4_four_coordinates(%tma_desc : !llvm.ptr, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32) {
  // expected-error @below {{Gather4 mode expects 5 coordinates}}
  nvvm.applypriority.async.bulk.tensor %tma_desc, box[%d0, %d1, %d2, %d3] mode = tile_gather4 : !llvm.ptr
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_gather4_four_coordinates(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %d3 : i32) {
  // expected-error @below {{Gather4 mode expects 5 coordinates}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2, %d3] mode = tile_gather4 : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_coordinate_tensor_size_mismatch(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %ts0 : i16) {
  // expected-error @below {{Expected coordinates size to be equal to tensor size}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] tensor_size[%ts0] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_lower_stride_without_tensor_size(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %lstrd0 : i32, %ustrd : i16) {
  // expected-error @below {{Expected tensor_size to be present when lower_stride is provided}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] lower_stride[%lstrd0] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_lower_stride_count(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %ts0 : i16, %ts1 : i16, %lstrd0 : i32, %lstrd1 : i32, %ustrd : i16) {
  // expected-error @below {{Expected lower_stride size to be equal to one less than tensor size}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] tensor_size[%ts0, %ts1] lower_stride[%lstrd0, %lstrd1] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_lower_stride_only(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %ts0 : i16, %ts1 : i16, %lstrd0 : i32) {
  // expected-error @below {{Expected lower_stride and upper_stride to be either both present or both absent}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_upper_stride_only(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %ts0 : i16, %ts1 : i16, %ustrd : i16) {
  // expected-error @below {{Expected lower_stride and upper_stride to be either both present or both absent}}
  // expected-error @below {{Expected lower_stride and upper_stride when overriding multiple tensor dimensions}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] tensor_size[%ts0, %ts1] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_dim_1d_with_upper_stride(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %ustrd : i16) {
  // expected-error @below {{Expected lower_stride and upper_stride to be either both present or both absent}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0] tensor_size[%ts0] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_im2col_dim_stride(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %d2 : i32, %ts0 : i16, %ts1 : i16, %ts2 : i16, %off0 : i16) {
  // expected-error @below {{Only tile mode supports override address with dim and stride}}
  // expected-error @below {{Expected lower_stride and upper_stride when overriding multiple tensor dimensions}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1, %d2] tensor_size[%ts0, %ts1, %ts2] im2col[%off0] mode = im2col : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_gather4_dim_stride(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %x0 : i32, %y0 : i32, %y1 : i32, %y2 : i32, %y3 : i32, %ts0 : i16, %ts1 : i16, %ts2 : i16, %ts3 : i16, %ts4 : i16) {
  // expected-error @below {{Only tile mode supports override address with dim and stride}}
  // expected-error @below {{Expected lower_stride and upper_stride when overriding multiple tensor dimensions}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%x0, %y0, %y1, %y2, %y3] tensor_size[%ts0, %ts1, %ts2, %ts3, %ts4] mode = tile_gather4 : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_2d_dim_without_stride(%tma_desc : !llvm.ptr, %override_addr : !llvm.ptr<1>, %d0 : i32, %d1 : i32, %ts0 : i16, %ts1 : i16) {
  // expected-error @below {{Expected lower_stride and upper_stride when overriding multiple tensor dimensions}}
  nvvm.applypriority.async.bulk.tensor.override %tma_desc, %override_addr, box[%d0, %d1] tensor_size[%ts0, %ts1] : !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

// The descriptor must be a generic pointer;
// custom assembly rejects the mismatch while resolving the implied type,
// so use the generic form.
llvm.func @applypriority_bulk_tensor_descriptor_address_space(%gptr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{operand #0 must be LLVM pointer in address space 0, but got '!llvm.ptr<1>'}}
  "nvvm.applypriority.async.bulk.tensor"(%gptr, %d0) <{operandSegmentSizes = array<i32: 1, 1, 0>}> : (!llvm.ptr<1>, i32) -> ()
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_descriptor_address_space(%gptr : !llvm.ptr<1>, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{operand #0 must be LLVM pointer in address space 0, but got '!llvm.ptr<1>'}}
  "nvvm.applypriority.async.bulk.tensor.override"(%gptr, %override_addr, %d0) <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0>}> : (!llvm.ptr<1>, !llvm.ptr<1>, i32) -> ()
  llvm.return
}

// -----

llvm.func @applypriority_bulk_nonglobal_pointer(%ptr : !llvm.ptr, %size : i32) {
  // expected-error @below {{operand #0 must be LLVM pointer in address space 1, but got '!llvm.ptr'}}
  "nvvm.applypriority.async.bulk"(%ptr, %size) : (!llvm.ptr, i32) -> ()
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_override_nonglobal_pointer(%tma_desc : !llvm.ptr, %ptr : !llvm.ptr, %d0 : i32) {
  // expected-error @below {{operand #1 must be LLVM pointer in address space 1, but got '!llvm.ptr'}}
  "nvvm.applypriority.async.bulk.tensor.override"(%tma_desc, %ptr, %d0) <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0>}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
  llvm.return
}

// -----

llvm.func @applypriority_bulk_tensor_coordinate_type(%tma_desc : !llvm.ptr, %d0 : i64) {
  // expected-error @below {{operand #1 must be variadic of 32-bit signless integer, but got 'i64'}}
  "nvvm.applypriority.async.bulk.tensor"(%tma_desc, %d0) <{operandSegmentSizes = array<i32: 1, 1, 0>}> : (!llvm.ptr, i64) -> ()
  llvm.return
}
