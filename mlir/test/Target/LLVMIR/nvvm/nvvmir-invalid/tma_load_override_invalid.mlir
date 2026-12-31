// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// -----

llvm.func @tma_load_override_addr_too_many_coordinates(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{expects coordinates between 1 to 5 dimension}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0, %d0, %d0, %d0] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_im2col_2d(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{to use im2col mode, the tensor has to be at least 3-dimensional}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] mode = im2col : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_im2col_offsets_mismatch(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 2 (provided 1)}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0, %d0] im2col[%off0] mode = im2col : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_im2col_w_offsets_mismatch(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 2 (provided 1)}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0] im2col[%off0] mode = im2col_w : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_tile_with_im2col_offsets(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %off0 : i16) {
  // expected-error @below {{im2col offsets expected 0 (provided 1)}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0] im2col[%off0] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_gather4_coordinates(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{Gather4 mode expects 5 coordinates}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_cta_multicast(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %mc : i16) {
  // expected-error @below {{Multicast is not supported with shared::cta mode.}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] multicast_mask = %mc : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>, i16
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_cta_group(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32) {
  // expected-error @below {{CTAGroup is not supported with shared::cta mode.}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] group = cta_1 : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_coord_tensor_size_mismatch(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16) {
  // expected-error @below {{Expected coordinates size to be equal to tensor size}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] tensor_size[%ts0] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_lower_stride_without_tensor_size(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %lstrd0 : i32, %ustrd : i16) {
  // expected-error @below {{Expected tensor_size to be present when lower_stride is provided}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] lower_stride[%lstrd0] upper_stride[%ustrd] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_lower_stride_tensor_size_mismatch(%dst : !llvm.ptr<3>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %ts1 : i16, %lstrd0 : i32, %lstrd1 : i32, %ustrd : i16) {
  // expected-error @below {{Expected lower_stride size to be equal to one less than tensor size}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] tensor_size[%ts0, %ts1] lower_stride[%lstrd0, %lstrd1] upper_stride[%ustrd] : !llvm.ptr<3>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_1d_with_stride(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %lstrd0 : i32, %ustrd : i16) {
  // expected-error @below {{Expected lower_stride size to be equal to one less than tensor size}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] tensor_size[%ts0] lower_stride[%lstrd0] upper_stride[%ustrd] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_stride_mismatch(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %ts1 : i16, %lstrd0 : i32) {
  // expected-error @below {{Expected lower_stride and upper_stride to be either both present or both absent}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_multi_dim_without_stride(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %ts1 : i16) {
  // expected-error @below {{Expected lower_stride and upper_stride when overriding multiple tensor dimensions}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] tensor_size[%ts0, %ts1] : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_im2col_dim_stride(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %off0 : i16, %ts0 : i16, %ts1 : i16, %ts2 : i16, %lstrd0 : i32, %lstrd1 : i32, %ustrd : i16) {
  // expected-error @below {{Only tile mode supports override address with dim and stride}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0, %d0] im2col[%off0] tensor_size[%ts0, %ts1, %ts2] lower_stride[%lstrd0, %lstrd1] upper_stride[%ustrd] mode = im2col : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_dim_16bit_multicast(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %mc : i16) {
  // expected-error @below {{Expected 32-bit multicast mask when overriding tensor dimensions}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0] tensor_size[%ts0] multicast_mask = %mc : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>, i16
  llvm.return
}

// -----

llvm.func @tma_load_override_addr_dim_stride_16bit_multicast(%dst : !llvm.ptr<7>, %tma_desc : !llvm.ptr, %mbar : !llvm.ptr<3>, %override_addr : !llvm.ptr<1>, %d0 : i32, %ts0 : i16, %ts1 : i16, %lstrd0 : i32, %ustrd : i16, %mc : i16) {
  // expected-error @below {{Expected 32-bit multicast mask when overriding tensor dimensions}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global.override %dst, %tma_desc, %mbar, %override_addr, box[%d0, %d0] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] upper_stride[%ustrd] multicast_mask = %mc : !llvm.ptr<7>, !llvm.ptr, !llvm.ptr<1>, i16
  llvm.return
}
