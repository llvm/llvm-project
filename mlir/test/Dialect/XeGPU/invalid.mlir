// RUN: mlir-opt %s -split-input-file -verify-diagnostics

// -----
func.func @create_nd_tdesc_1(%src: memref<24xf32>) {
  // expected-error@+1 {{Expecting the TensorDesc rank is not greater than the ranks of shape, strides or the memref source}}
  %1 = xegpu.create_nd_tdesc %src : memref<24xf32> -> !xegpu.tensor_desc<8x16xf32>
  return
}

// -----

// Explicit shape/strides on a memref source is deprecated and rejected.
func.func @create_nd_tdesc_memref_explicit_shape(%src: memref<?x?xf16>,
    %h: index, %w: index) {
  %c1 = arith.constant 1 : index
  // expected-error@+1 {{shape and strides should not be specified for a memref source}}
  %1 = xegpu.create_nd_tdesc %src, shape: [%h, %w], strides: [%w, %c1]
    : memref<?x?xf16> -> !xegpu.tensor_desc<8x16xf16>
  return
}

// -----

func.func @create_nd_tdesc_2(%src: memref<24x32xf32>) {
  // expected-error@+1 {{TensorDesc should have the same element type with the source if it is a memref}}
  %1 = xegpu.create_nd_tdesc %src : memref<24x32xf32> -> !xegpu.tensor_desc<8x16xf16>
  return
}

// -----
func.func @create_nd_tdesc_3(%src: memref<2x24x32xf32, 3>) {
  // expected-error@+1 {{SLM is only supported for 1D block tensor}}
  %1 = xegpu.create_nd_tdesc %src : memref<2x24x32xf32, 3> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<memory_space = slm>>
  return
}

// -----
func.func @create_nd_tdesc_4(%src: memref<2x24x32xf32, 3>) {
  // expected-error@+1 {{Memory space mismatch}}
  %1 = xegpu.create_nd_tdesc %src : memref<2x24x32xf32, 3> -> !xegpu.tensor_desc<16xf32>
  return
}

// -----
func.func @create_nd_tdesc_5(%src: memref<128x128xf32>) {
  // expected-error@+1 {{cannot distribute [128, 128] using #xegpu.layout<sg_layout = [4, 2], sg_data = [24, 48]>}}
  %1 = xegpu.create_nd_tdesc %src : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [4, 2], sg_data = [24, 48]>>
  return
}

// -----
func.func @create_nd_tdesc_6(%src: memref<128x128xf32>) {
  // expected-error@+1 {{cannot distribute [128, 128] using #xegpu.layout<sg_layout = [4, 2], sg_data = [32, 64], inst_data = [24, 48]>}}
  %1 = xegpu.create_nd_tdesc %src : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [4, 2], sg_data = [32, 64], inst_data = [24, 48]>>
  return
}

// -----
func.func @create_nd_tdesc_7(%src: memref<128x128xf32>) {
  // expected-error@+1 {{cannot distribute [128, 128] using #xegpu.layout<sg_layout = [4, 2], sg_data = [32, 64], inst_data = [64, 32]>}}
  %1 = xegpu.create_nd_tdesc %src : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32, #xegpu.layout<sg_layout = [4, 2], sg_data = [32, 64], inst_data = [64, 32]>>
  return
}

// -----
func.func @create_nd_tdesc_8(%src: ui64) {
  // expected-error@+1 {{'xegpu.create_nd_tdesc' op expecting strides and shape to be present for integer source}}
  %1 = xegpu.create_nd_tdesc %src : ui64-> !xegpu.tensor_desc<128x128xf32>
  return
}

// -----
func.func @create_nd_tdesc_9(%src: ui64) {
  // expected-error@+1 {{expecting strides and shape to be present for integer source}}
  %1 = xegpu.create_nd_tdesc %src : ui64-> !xegpu.tensor_desc<128x128xf32>
  return
}

// -----
func.func @create_nd_tdesc_10(%src: memref<24xindex>) {
  // expected-error @+1 {{unsupported element type 'index': expected integer or float}}
  %1 = xegpu.create_nd_tdesc %src : memref<24xindex> -> !xegpu.tensor_desc<24xindex>
  return
}

// -----
func.func @prefetch_nd_vc_1(%src: memref<24x32xf16>) {
  %1 = xegpu.create_nd_tdesc %src : memref<24x32xf16> -> !xegpu.tensor_desc<8x16xf16>
  // expected-error@+1 {{invalid l1_hint: #xegpu.cache_hint<write_back>}}
  xegpu.prefetch_nd %1[0, 0] <{l1_hint = #xegpu.cache_hint<write_back>}> : !xegpu.tensor_desc<8x16xf16>
  return
}

// -----
func.func @load_nd_vc_1(%src: memref<8x16xf16>) {
  %1 = xegpu.create_nd_tdesc %src : memref<8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
  // expected-error@+1 {{invalid l1_hint: #xegpu.cache_hint<write_back>}}
  %2 = xegpu.load_nd %1[0, 0] <{l1_hint = #xegpu.cache_hint<write_back>}>
      : !xegpu.tensor_desc<8x16xf16> -> vector<4x16x2xf16>
  return
}

// -----
func.func @load_nd_vc_3(%src: memref<8x16xf16>) {
  %1 = xegpu.create_nd_tdesc %src : memref<8x16xf16> -> !xegpu.tensor_desc<16xf16>
  // expected-warning@+1 {{Invalid Packed Attr.}}
  %2 = xegpu.load_nd %1[0] <{packed, l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
        : !xegpu.tensor_desc<16xf16> -> vector<16xf16>
  return
}

// -----
func.func @load_nd_vc_4(%src: memref<24x32xf32>) {
  %1 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
    !xegpu.tensor_desc<8x16xf32>
  // expected-error@+1 {{Result shape [8, 1] is not consistent with tensor descriptor}}
  %2 = xegpu.load_nd %1[0, 0] <{l1_hint = #xegpu.cache_hint<cached>,
      l2_hint = #xegpu.cache_hint<uncached>}>
    : !xegpu.tensor_desc<8x16xf32> -> vector<8x1xf32>
  return
}

// -----
func.func @subgroup_load_nd_9(%src: memref<4x8x16xf16>) {
  %1 = xegpu.create_nd_tdesc %src : memref<4x8x16xf16> -> !xegpu.tensor_desc<4x8x16xf16>
  // expected-error@+1 {{Result shape [4, 8, 8] is not consistent with tensor descriptor}}
  %2 = xegpu.load_nd %1[0, 0, 0] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}> : !xegpu.tensor_desc<4x8x16xf16> -> vector<4x8x8xf16>
  return
}

// -----
func.func @subgroup_load_nd_offset_1(%src: memref<4x8x16xf16>, %x : index) {
  %1 = xegpu.create_nd_tdesc %src: memref<4x8x16xf16> -> !xegpu.tensor_desc<16xf16>
// expected-error@+1 {{Mismatched ranks between offsets and tensor descriptor}}
  %2 = xegpu.load_nd %1[0, 0] : !xegpu.tensor_desc<16xf16> -> vector<16xf16>
  return
}

// -----
func.func @subgroup_load_nd_offset_2(%src: memref<4x8x16xf16>, %x : index) {
  %3 = xegpu.create_nd_tdesc %src: memref<4x8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
    // expected-error@+1 {{Mismatched ranks between offsets and tensor descriptor}}
  xegpu.prefetch_nd %3[0] : !xegpu.tensor_desc<8x16xf16>
  return
}

// -----
func.func @subgroup_load_nd_offset_3(%src: memref<4x8x16xf16>, %x : index) {
  %3 = xegpu.create_nd_tdesc %src: memref<4x8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
  %5 = xegpu.load_nd %3[0, 0] : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
    // expected-error@+1 {{Mismatched ranks between offsets and tensor descriptor}}
  xegpu.store_nd %5, %3[%x] : vector<8x16xf16>, !xegpu.tensor_desc<8x16xf16>
  return
}

// -----
func.func @load_nd_layout(%src: memref<24x32xf32>) {
  %1 = xegpu.create_nd_tdesc %src : memref<24x32xf32> -> !xegpu.tensor_desc<16xf32>
  // expected-error@+1 {{Result shape [3] is not a valid distribution for tensor descriptor}}
  %2 = xegpu.load_nd %1[0] <{l1_hint = #xegpu.cache_hint<cached>,
      l2_hint = #xegpu.cache_hint<uncached>}> : !xegpu.tensor_desc<16xf32> -> vector<3xf32>
  return
}

// -----
func.func @load_nd_simt(%src: memref<24x32xf32>) {
  %1 = xegpu.create_nd_tdesc %src : memref<24x32xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>>
  // expected-error@+1 {{TensorDesc doesn't need LayoutAttr for SIMT code}}
  %2 = xegpu.load_nd %1[0, 0] : !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<8xf32>
  return
}

// -----
func.func @store_nd_vc_1(%dst: memref<24x32xf16>) {
  %1 = arith.constant dense<1.0>: vector<24x32xf16>
  %2 = xegpu.create_nd_tdesc %dst : memref<24x32xf16> -> !xegpu.tensor_desc<24x32xf16>
  // expected-error@+1 {{invalid l1_hint: #xegpu.cache_hint<streaming>}}
  xegpu.store_nd %1, %2[0, 0] <{l1_hint = #xegpu.cache_hint<streaming>}> : vector<24x32xf16>, !xegpu.tensor_desc<24x32xf16>
  return
}

// -----
func.func @store_nd_vc_3(%dst: memref<24x32xf16>) {
  %1 = arith.constant dense<1.0>: vector<2x24x32xf16>
  %2 = xegpu.create_nd_tdesc %dst : memref<24x32xf16> -> !xegpu.tensor_desc<24x32xf16, #xegpu.block_tdesc_attr<array_length = 2>>
  // expected-error@+1 {{array length is not supported by store_nd}}
  xegpu.store_nd %1, %2[0, 0]: vector<2x24x32xf16>, !xegpu.tensor_desc<24x32xf16, #xegpu.block_tdesc_attr<array_length = 2>>
  return
}

// -----
func.func @store_nd_vc_4(%dst: memref<8x24x32xf16>) {
  %1 = arith.constant dense<1.0>: vector<8x24x16xf16>
  %2 = xegpu.create_nd_tdesc %dst : memref<8x24x32xf16> -> !xegpu.tensor_desc<8x24x32xf16>
  // expected-error@+1 {{Value shape [8, 24, 16] is not consistent with tensor descriptor}}
  xegpu.store_nd %1, %2[0, 0, 0] <{l1_hint = #xegpu.cache_hint<write_back>, l2_hint = #xegpu.cache_hint<uncached>}> : vector<8x24x16xf16>, !xegpu.tensor_desc<8x24x32xf16>
  return
}

// -----
func.func @store_nd_simt(%dst: memref<24x32xf32>, %data: vector<3xf32>) {
  %1 = xegpu.create_nd_tdesc %dst : memref<24x32xf32> -> !xegpu.tensor_desc<16xf32>
  // expected-error@+1 {{Value shape [3] is not a valid distribution for tensor descriptor}}
  xegpu.store_nd %data, %1[0] : vector<3xf32>, !xegpu.tensor_desc<16xf32>
  return
}

// -----
func.func @store_nd_simt(%src: memref<24x32xf32>, %data: vector<8xf32>) {
  %1 = xegpu.create_nd_tdesc %src : memref<24x32xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>>
  // expected-error@+1 {{TensorDesc doesn't need LayoutAttr for SIMT code}}
  xegpu.store_nd %data, %1[0, 0] : vector<8xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>>
  return
}

// -----
func.func @store_nd_vc_5(%dst: memref<24x32xf32>, %data: vector<8x1xf32>) {
  %1 = xegpu.create_nd_tdesc %dst : memref<24x32xf32> ->
    !xegpu.tensor_desc<8x16xf32>
  // expected-error@+1 {{Value shape [8, 1] is not consistent with tensor descriptor}}
  xegpu.store_nd %data, %1[0, 0] : vector<8x1xf32>, !xegpu.tensor_desc<8x16xf32>
  return
}

// -----
func.func @prefetch_vc_2(%src: memref<?xf32>) {
  %0 = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  // expected-error@+1 {{invalid l1_hint: #xegpu.cache_hint<write_back>}}
  xegpu.prefetch %src[%0] <{l1_hint = #xegpu.cache_hint<write_back>}> : memref<?xf32>, vector<4xindex>
  return
}

// -----
func.func @load_gather_vc_2(%src: memref<?xf32>) {
  %0 = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %1 = arith.constant dense<1>: vector<4xi1>
  // expected-error@+1 {{invalid l1_hint: #xegpu.cache_hint<write_back>}}
  %2 = xegpu.load %src[%0], %1 <{l1_hint = #xegpu.cache_hint<write_back>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @load_gather_vc_3(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<8xi1>
  // expected-error@+1 {{Expecting offsets and mask to have the same shape}}
  %2 = xegpu.load %src[%offsets], %mask
      : memref<?xf32>, vector<4xindex>, vector<8xi1> -> vector<4xf32>
  return
}

// -----
func.func @load_gather_simt_1(%src: memref<?xf32>) {
  %0 = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %1 = arith.constant dense<1>: vector<4xi1>
  // expected-error@+1 {{Value shape must match mask shape}}
  %2 = xegpu.load %src[%0], %1
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<6xf32>
  return
}

// -----
// A scalar mask and offset stand for a single element, so they cannot carry a
// wider value. This was the old chunk_size form.
func.func @load_gather_simt_2(%src: memref<?xf32>) {
  %0 = arith.constant 0 : index
  %1 = arith.constant 1 : i1
  // expected-error@+1 {{Value shape must match mask shape}}
  %2 = xegpu.load %src[%0], %1 : memref<?xf32>, index, i1 -> vector<8xf32>
  return
}

// -----
// Same for a size-1 mask and offset.
func.func @load_gather_simt_3(%src: memref<?xf32>) {
  %0 = arith.constant dense<0> : vector<1xindex>
  %1 = arith.constant dense<1>: vector<1xi1>
  // expected-error@+1 {{Value shape must match mask shape}}
  %2 = xegpu.load %src[%0], %1
      : memref<?xf32>, vector<1xindex>, vector<1xi1> -> vector<8xf32>
  return
}

// -----
func.func @store_scatter_vc_2(%dst: memref<?xf32>) {
  %0 = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %1 = arith.constant dense<1>: vector<4xi1>
  %2 = arith.constant dense<2.9>: vector<4xf32>
  // expected-error@+1 {{invalid l1_hint: #xegpu.cache_hint<streaming>}}
  xegpu.store %2, %dst[%0], %1 <{l1_hint = #xegpu.cache_hint<streaming>}>
      : vector<4xf32>, memref<?xf32>, vector<4xindex>, vector<4xi1>
  return
}

// -----
func.func @store_scatter_vc_3(%dst: memref<?xf32>) {
  %0 = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %1 = arith.constant dense<1>: vector<8xi1>
  %2 = arith.constant dense<2.9>: vector<4xf32>
  // expected-error@+1 {{Expecting offsets and mask to have the same shape}}
  xegpu.store %2, %dst[%0], %1
      : vector<4xf32>, memref<?xf32>, vector<4xindex>, vector<8xi1>
  return
}

// -----
func.func @store_scatter_simt_1(%dst: memref<?xf32>) {
  %0 = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %1 = arith.constant dense<1>: vector<4xi1>
  %2 = arith.constant dense<2.9>: vector<6xf32>
  // expected-error@+1 {{Value shape must match mask shape}}
  xegpu.store %2, %dst[%0], %1
      : vector<6xf32>, memref<?xf32>, vector<4xindex>, vector<4xi1>
  return
}

// -----
// A scalar mask and offset cannot carry a wider value on the store side either.
func.func @store_scatter_simt_2(%dst: memref<?xf32>) {
  %0 = arith.constant 0 : index
  %1 = arith.constant 1 : i1
  %2 = arith.constant dense<2.9>: vector<8xf32>
  // expected-error@+1 {{Value shape must match mask shape}}
  xegpu.store %2, %dst[%0], %1 : vector<8xf32>, memref<?xf32>, index, i1
  return
}

// -----
func.func @prefetch_offset_wi_1(%src: memref<4x4xf32>) {
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  // expected-error@+1 {{op operand #0 must be 1D memref}}
  xegpu.prefetch %src[%offsets]: memref<4x4xf32>, vector<1xindex>
  return
}

// -----
func.func @prefetch_offset_wi_4(%src: memref<16xf32>) {
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  // expected-error@+1 {{offset_align_byte only allowed with integer source.}}
  xegpu.prefetch %src[%offsets] <{offset_align_byte = 4}> : memref<16xf32>, vector<1xindex>
  return
}

// -----
func.func @prefetch_offset_wi_5(%src: i64) {
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  // expected-error@+1 {{offset_align_byte is required with integer source.}}
  xegpu.prefetch %src[%offsets] : i64, vector<1xindex>
  return
}

// -----
func.func @load_gather_offset_sg(%src: memref<?xf16>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<8xi1>
  // expected-error@+1 {{Expecting offsets and mask to have the same shape}}
  %2 = xegpu.load %src[%offsets], %mask
        : memref<?xf16>, vector<4xindex>, vector<8xi1>
          -> vector<4xf16>
  return
}

// -----
func.func @store_scatter_offset_wi_2(%src: memref<4x4xf16>) {
  %val = arith.constant dense<2.9>: vector<4xf16>
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  %mask = arith.constant dense<1>: vector<1xi1>
  // expected-error@+1 {{op operand #1 must be 1D memref}}
  xegpu.store %val, %src[%offsets], %mask
        : vector<4xf16>, memref<4x4xf16>, vector<1xindex>, vector<1xi1>
  return
}

// -----
func.func @store_scatter_offset_wi_4(%src: !xegpu.tensor_desc<1x1xf32>) {
  %val = arith.constant dense<2.9>: vector<1xf16>
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  %mask = arith.constant dense<1>: vector<1xi1>
  // expected-error@+1 {{op operand #1 must be 1D memref}}
  xegpu.store %val, %src[%offsets], %mask
        : vector<1xf16>, !xegpu.tensor_desc<1x1xf32>, vector<1xindex>, vector<1xi1>
  return
}

// -----
func.func @load_gather_offset_wi_4(%src: !xegpu.tensor_desc<1x2xf16>) {
  %mask = arith.constant dense<1>: vector<1xi1>
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  // expected-error@+1 {{op operand #0 must be 1D memref}}
  %2 = xegpu.load %src[%offsets], %mask : !xegpu.tensor_desc<1x2xf16>, vector<1xindex>, vector<1xi1> -> vector<2xf16>
  return
}

// -----
func.func @load_gather_offset_wi_1(%src: memref<4x4xf32>) {
  %mask = arith.constant dense<1>: vector<1xi1>
  %offsets = arith.constant dense<[0]> : vector<1xindex>
  // expected-error@+1 {{op operand #0 must be 1D memref}}
  %2 = xegpu.load %src[%offsets], %mask : memref<4x4xf32>,  vector<1xindex>, vector<1xi1> -> vector<2xf32>
  return
}

// -----
func.func @dpas_vc_1(%a : vector<8x8xf16>, %b: vector<16x16xf16>) {
  // expected-error@+1 {{K-dimension mismatch}}
  %1 = xegpu.dpas %a, %b : vector<8x8xf16>, vector<16x16xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_vc_2(%a : vector<8x8x2xf16>, %b: vector<8x16x2xf16>) {
  // expected-error@+1 {{'xegpu.dpas' op Rank mismatch among A, B, and result}}
  %1 = xegpu.dpas %a, %b : vector<8x8x2xf16>, vector<8x16x2xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_3(%a : vector<8x8xf16>, %b: vector<16x16xf16>) {
  // expected-error@+1 {{K-dimension mismatch}}
  %1 = xegpu.dpas %a, %b : vector<8x8xf16>, vector<16x16xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_4(%a : vector<16x16xf16>, %b: vector<16x16xf16>) {
  // expected-error@+1 {{M-dimension mismatch}}
  %1 = xegpu.dpas %a, %b : vector<16x16xf16>, vector<16x16xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_5(%a : vector<8x16xf16>, %b: vector<16x8xf16>) {
  // expected-error@+1 {{N-dimension mismatch}}
  %1 = xegpu.dpas %a, %b : vector<8x16xf16>, vector<16x8xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @tensor_desc_invalid_rank_1(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{expected non-zero rank tensor}}
      !xegpu.tensor_desc<f32>
  return
}

// -----
func.func @tensor_desc_dynamic_shape(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{expected static shape}}
      !xegpu.tensor_desc<?xf32, #xegpu.layout<inst_data = [8]>>
  return
}

// -----
func.func @tensor_desc_1D_invalid_map_layout(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{expected layout rank to match tensor rank}}
      !xegpu.tensor_desc<16xf32,  #xegpu.layout<lane_layout = [2, 16], lane_data = [1, 1]>>
  return
}

// -----
func.func @tensor_desc_1D_invalid_map_data(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{expected layout rank to match tensor rank}}
      !xegpu.tensor_desc<16xf32,  #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>>
  return
}

// -----
func.func @tensor_desc_invalid_map_layout(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{cannot distribute [4, 8] using #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}}
      !xegpu.tensor_desc<4x8xf32,  #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>>
  return
}

// -----
func.func @tensor_desc_invalid_map_layout_1(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{cannot distribute [4, 8] using #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 1]>}}
      !xegpu.tensor_desc<4x8xf32,  #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 1]>>
  return
}

// -----
func.func @tensor_desc_invalid_map_data_1(%src: memref<24x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<24x32xf32> ->
      // expected-error@+1 {{cannot distribute [4, 8] using #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 2]>}}
      !xegpu.tensor_desc<4x8xf32,  #xegpu.layout<lane_layout = [8, 2], lane_data = [1, 2]>>
  return
}

// -----
func.func @convert_layout_unmatch(%a: vector<32x64xf16>) {
  // expected-error@+1 {{expected input layout and target layout be WgLayout or SgLayout at the same time}}
  %2 = xegpu.convert_layout %a <{input_layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 16], lane_layout = [1, 16], lane_data = [1, 1]>,
                                target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<32x64xf16>
  gpu.return
}

// -----
func.func @layout_rank_mismatch_sg_lane(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected sg_layout and lane_layout to have the same rank}}
      <{layout = #xegpu.layout<sg_layout = [1, 1, 1], sg_data = [16, 2, 1], lane_layout = [8, 1], lane_data = [1, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_rank_mismatch_sg_inst(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected sg_layout and inst_data to have the same rank}}
      <{layout = #xegpu.layout<sg_layout = [1, 1, 1], sg_data = [16, 2, 1], inst_data = [16, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_rank_mismatch_inst_lane(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected inst_data and lane_layout to have the same rank}}
      <{layout = #xegpu.layout<inst_data = [16, 2, 1], lane_layout = [8, 1], lane_data = [1, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_rank_mismatch_lane_data(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected lane_data and lane_layout to have the same rank}}
      <{layout = #xegpu.layout<inst_data = [16, 2], lane_layout = [8, 1], lane_data = [1, 2, 1]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_rank_mismatch_sg_data(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected sg_data and sg_layout to have the same rank}}
      <{layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [16, 2, 1], inst_data = [16, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_rank_mismatch_tensor(%src: memref<16x32xf32>) {
  %0 = xegpu.create_nd_tdesc %src : memref<16x32xf32> ->
      // expected-error@+1 {{expected layout rank to match tensor rank}}
      !xegpu.tensor_desc<16x2xf32,
        #xegpu.layout<sg_layout = [1], sg_data = [32], inst_data = [16]>>
  return
}

// -----
func.func @layout_sg_data_missing(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{sg_layout and sg_data must be used together}}
      <{layout = #xegpu.layout<sg_layout = [2, 1], lane_layout = [8, 1], lane_data = [1, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_lane_data_missing(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{lane_layout and lane_data must be used together}}
      <{layout = #xegpu.layout<inst_data = [16, 2], lane_layout = [16, 1]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_order_without_layout(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected sg_layout/lane_layout being used with order}}
      <{layout = #xegpu.layout<inst_data = [16, 2], order = [0, 1]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_order_rank_mismatch_sg(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected order and sg_layout to have the same rank}}
      <{layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [16, 2], order = [0, 1, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
func.func @layout_order_rank_mismatch_lane(%src: memref<?xf32>) {
  %offsets = arith.constant dense<[0, 8, 16, 24]> : vector<4xindex>
  %mask = arith.constant dense<1>: vector<4xi1>
  %2 = xegpu.load %src[%offsets], %mask
      // expected-error@below {{expected order and lane_layout to have the same rank}}
      <{layout = #xegpu.layout<lane_layout = [8, 1], lane_data = [1, 2], order = [0, 1, 2]>}>
      : memref<?xf32>, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return
}

// -----
#l = #xegpu.layout<sg_layout = [16, 1, 1], sg_data = [1, 8, 2]>
// expected-error@+1 {{repeated dim (2) in slice attribute}}
#s = #xegpu.slice<#l, dims = [2, 2]>
func.func @slice_attr_repeat_dim() {
  %offsets = arith.constant {layout_result_0 = #s} dense<0.8> : vector<16x8xindex>
  return
}

// -----
func.func @create_mem_desc_non_slm() {
  %m = memref.alloca() alignment = 1024 : memref<2048xi8, 1>
  // expected-error@+1 {{operand #0 must be reside in share memory and statically shaped memref }}
  %mem_desc = xegpu.create_mem_desc %m : memref<2048xi8, 1> -> !xegpu.mem_desc<16x64xf16>
  return
}

// -----
func.func @create_mem_desc_mismatch_sizes() {
  %m = memref.alloca() alignment = 1024 : memref<2048xi8, 3>
  // expected-error@+1 {{failed to verify that all of {source, mem_desc} have same size in bits}}
  %mem_desc = xegpu.create_mem_desc %m : memref<2048xi8, 3> -> !xegpu.mem_desc<16x32xf16>
  return
}

// -----
func.func @load_mem_desc_mismatch_element_type(%arg0: !xegpu.mem_desc<16x64xf16>) {
  // expected-error@+1 {{failed to verify that all of {mem_desc, res} have same element type}}
  %data = xegpu.load_matrix %arg0[8, 8]: !xegpu.mem_desc<16x64xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @load_mem_desc_invalid_result_size(%arg0: !xegpu.mem_desc<16x64xf16>) {
  // expected-error@+1 {{data shape must not exceed mem_desc shape}}
  %data = xegpu.load_matrix %arg0[8, 8]: !xegpu.mem_desc<16x64xf16> -> vector<32x16xf16>
  return
}

// -----
func.func @load_mem_desc_1d_exceeds_shape(%arg0: !xegpu.mem_desc<16xf16>) {
  // expected-error@+1 {{data shape must not exceed mem_desc shape}}
  %data = xegpu.load_matrix %arg0[0]: !xegpu.mem_desc<16xf16> -> vector<32xf16>
  return
}

// -----
func.func @store_mem_desc_mismatch_element_type(%arg0: !xegpu.mem_desc<16x64xf16>, %arg1: vector<16x16xf32>) {
  // expected-error@+1 {{failed to verify that all of {mem_desc, data} have same element type}}
  xegpu.store_matrix %arg1, %arg0[8, 8] : vector<16x16xf32>, !xegpu.mem_desc<16x64xf16>
  return
}

// -----
func.func @store_mem_desc_invalid_data_size(%arg0: !xegpu.mem_desc<16x64xf16>, %arg1: vector<32x32xf16>) {
  // expected-error@+1 {{data shape must not exceed mem_desc shape}}
  xegpu.store_matrix %arg1, %arg0[8, 8] : vector<32x32xf16>, !xegpu.mem_desc<16x64xf16>
  return
}

// -----
func.func @store_mem_desc_1d_exceeds_shape(%arg0: !xegpu.mem_desc<16xf16>, %arg1: vector<32xf16>) {
  // expected-error@+1 {{data shape must not exceed mem_desc shape}}
  xegpu.store_matrix %arg1, %arg0[0] : vector<32xf16>, !xegpu.mem_desc<16xf16>
  return
}

// -----
func.func @simt_store_matrix_vector_nonlinear(%arg0: !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [32, 1]>>, %arg1: vector<2x16xf32>) {
  // expected-error@+1 {{With subgroup_block_io, accessed data must be contiguous and coalesced}}
  xegpu.store_matrix %arg1, %arg0[0, 0] <{subgroup_block_io, layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>}> :
        vector<2x16xf32>, !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [32, 1]>>
  return
}

// -----
func.func @simt_store_matrix_vector_noncoalesced(%arg0: !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [1, 32], block = [1, 16]>>, %arg1: vector<16x2xf32>) {
  // expected-error@+1 {{With subgroup_block_io, the distributed dimensions must be contiguous}}
  xegpu.store_matrix %arg1, %arg0[0, 0] <{subgroup_block_io, layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 2]>}> :
        vector<16x2xf32>, !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [1, 32], block = [1, 16]>>
  return
}

// -----
func.func @simt_store_matrix_vector_noncoalesced(%arg0: !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [32, 1], block = [1, 17]>>, %arg1: vector<16x2xf32>) {
  // expected-error@+1 {{With subgroup_block_io, the block shape must match the lane layout}}
  xegpu.store_matrix %arg1, %arg0[0, 0] <{subgroup_block_io, layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> :
        vector<16x2xf32>, !xegpu.mem_desc<32x32xf32, #xegpu.mem_layout<stride = [32, 1], block = [1, 17]>>
  return
}

// -----
func.func @truncf_invalid_result_size(%a: vector<8x16xf16>) {
  // expected-error@+1 {{op input type must be wider than result type}}
  %1 = xegpu.truncf %a : vector<8x16xf16> -> vector<8x16xf32>
  return
}

// -----
func.func @lane_shuffle_single_element(%a: vector<1xi32>) {
  // expected-error@+1 {{op requires a source vector with at least 2 elements}}
  %1 = xegpu.lane_shuffle %a pack : vector<1xi32>
  return
}

// -----
func.func @dpas_mx_acc_result_type_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>, %acc: vector<8x16xbf16>) {
  // expected-error@+1 {{Accumulator type must match result type.}}
  %1 = xegpu.dpas_mx %a, %b, %acc : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>, vector<8x16xbf16>) -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_mx_a_not_2d(%a : vector<128xf8E5M2>, %b: vector<16x16xf8E5M2>) {
  // expected-error@+1 {{A operand must be at least a 2D vector.}}
  %1 = xegpu.dpas_mx %a, %b : (vector<128xf8E5M2>, vector<16x16xf8E5M2>) -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_mx_b_not_2d(%a : vector<8x16xf8E5M2>, %b: vector<256xf8E5M2>) {
  // expected-error@+1 {{B operand must be at least a 2D vector.}}
  %1 = xegpu.dpas_mx %a, %b : (vector<8x16xf8E5M2>, vector<256xf8E5M2>) -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_mx_result_not_2d(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>) {
  // expected-error@+1 {{Result must be at least a 2D vector.}}
  %1 = xegpu.dpas_mx %a, %b : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>) -> vector<128xf32>
  return
}

// -----
func.func @dpas_mx_k_dimension_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<8x16xf8E5M2>) {
  // expected-error@+1 {{K-dimension mismatch: A has K=16 but B has K=8.}}
  %1 = xegpu.dpas_mx %a, %b : (vector<8x16xf8E5M2>, vector<8x16xf8E5M2>) -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_mx_m_dimension_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>) {
  // expected-error@+1 {{M-dimension mismatch: A has M=8 but result has M=16.}}
  %1 = xegpu.dpas_mx %a, %b : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>) -> vector<16x16xf32>
  return
}

// -----
func.func @dpas_mx_n_dimension_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>) {
  // expected-error@+1 {{N-dimension mismatch: B has N=16 but result has N=8.}}
  %1 = xegpu.dpas_mx %a, %b : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>) -> vector<8x8xf32>
  return
}


// -----
func.func @dpas_mx_scale_a_m_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>, %acc: vector<8x16xf32>, %scale_a: vector<4x2xf8E8M0FNU>) {
  // expected-error@+1 {{Scale A M dimension [4] must match A M dimension [8].}}
  %1 = xegpu.dpas_mx %a, %b, %acc scale_a = %scale_a : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>, vector<8x16xf32>, vector<4x2xf8E8M0FNU>) -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_mx_scale_b_n_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>, %acc: vector<8x16xf32>, %scale_a: vector<8x2xf8E8M0FNU>, %scale_b: vector<2x8xf8E8M0FNU>) {
  // expected-error@+1 {{Scale B N dimension [8] must match B N dimension [16].}}
  %1 = xegpu.dpas_mx %a, %b, %acc scale_a = %scale_a scale_b = %scale_b : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>, vector<8x16xf32>, vector<8x2xf8E8M0FNU>, vector<2x8xf8E8M0FNU>) -> vector<8x16xf32>
  return
}

// -----
func.func @dpas_mx_scale_k_mismatch(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>, %acc: vector<8x16xf32>, %scale_a_val: vector<8x2xf8E8M0FNU>, %scale_b_val: vector<4x16xf8E8M0FNU>) {
  // expected-error@+1 {{Scale K dimension mismatch: scale_a has K=2 but scale_b has K=4.}}
  %1 = xegpu.dpas_mx %a, %b, %acc scale_a = %scale_a_val scale_b = %scale_b_val : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>, vector<8x16xf32>, vector<8x2xf8E8M0FNU>, vector<4x16xf8E8M0FNU>) -> vector<8x16xf32>
  return
}

// -----
#layout_a = #xegpu.layout<sg_layout = [1, 1], sg_data = [8, 32]>
#layout_b = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 16]>
#layout_cd = #xegpu.layout<sg_layout = [1, 1], sg_data = [8, 16]>
func.func @dpas_mx_layout_not_distributable(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>) {
  // expected-error@+1 {{A shape is not distributable with the layout}}
  %1 = xegpu.dpas_mx %a, %b <{layout_a = #layout_a, layout_b = #layout_b, layout_cd = #layout_cd}> : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>) -> vector<8x16xf32>
  return
}

// -----
#layout_a_scale_invalid = #xegpu.layout<sg_layout = [1, 1], sg_data = [5, 3]>
func.func @dpas_mx_scale_a_layout_not_distributable(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>, %acc: vector<8x16xf32>, %scale_a_val: vector<8x2xf8E8M0FNU>) {
  // expected-error@+1 {{ScaleA shape is not distributable with the layout}}
  %1 = xegpu.dpas_mx %a, %b, %acc scale_a = %scale_a_val <{layout_a_scale = #layout_a_scale_invalid}> : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>, vector<8x16xf32>, vector<8x2xf8E8M0FNU>) -> vector<8x16xf32>
  return
}

// -----
#layout_b_scale_invalid = #xegpu.layout<sg_layout = [1, 1], sg_data = [3, 11]>
func.func @dpas_mx_scale_b_layout_not_distributable(%a : vector<8x16xf8E5M2>, %b: vector<16x16xf8E5M2>, %acc: vector<8x16xf32>, %scale_a_val: vector<8x2xf8E8M0FNU>, %scale_b_val: vector<2x16xf8E8M0FNU>) {
  // expected-error@+1 {{ScaleB shape is not distributable with the layout}}
  %1 = xegpu.dpas_mx %a, %b, %acc scale_a = %scale_a_val scale_b = %scale_b_val <{layout_b_scale = #layout_b_scale_invalid}> : (vector<8x16xf8E5M2>, vector<16x16xf8E5M2>, vector<8x16xf32>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<8x16xf32>
  return
}

// -----
func.func @contiguity_too_small(%src: i64, %offset: vector<16xindex>, %mask: vector<16xi1>) {
  // expected-error@+1 {{contiguity = 1 (must be >= 2)}}
  %val = xegpu.load %src[%offset], %mask <{contiguity = 1 : i64}>
      : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  return
}

// -----
func.func @contiguity_does_not_divide(%src: i64, %offset: vector<6xindex>, %mask: vector<6xi1>) {
  // expected-error@+1 {{contiguity = 4 (must divide the innermost offsets dim 6)}}
  %val = xegpu.load %src[%offset], %mask <{contiguity = 4 : i64}>
      : i64, vector<6xindex>, vector<6xi1> -> vector<6xf32>
  return
}

// -----
func.func @create_mem_desc_non_contiguous() {
  %m = memref.alloca() alignment = 1024 : memref<32x64xf16, 3>
  %m_sub = memref.subview %m[0, 0][16, 32][1, 1] : memref<32x64xf16, 3> to memref<16x32xf16, strided<[64, 1]>, 3>
  // expected-error@+1 {{source memref must be contiguous.}}
  %mem_desc = xegpu.create_mem_desc %m_sub : memref<16x32xf16, strided<[64, 1]>, 3> -> !xegpu.mem_desc<16x32xf16>
  return
}

// -----
func.func @load_nd_sub_byte_packed(%src: memref<64x64xf4E2M1FN>) {
  %0 = xegpu.create_nd_tdesc %src : memref<64x64xf4E2M1FN> -> !xegpu.tensor_desc<32x16xf4E2M1FN>
  // expected-error@+1 {{packed is not supported for sub-byte element type 'f4E2M1FN'}}
  %1 = xegpu.load_nd %0[0, 0] <{packed}> : !xegpu.tensor_desc<32x16xf4E2M1FN> -> vector<4x16x8xf4E2M1FN>
  return
}

// -----
#l = #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>
func.func @load_nd_sub_byte_packed_layout(%src: memref<64x64xf4E2M1FN>) {
  %0 = xegpu.create_nd_tdesc %src : memref<64x64xf4E2M1FN> -> !xegpu.tensor_desc<64x16xf4E2M1FN, #l>
  // expected-error@+1 {{lane_data = 8 on dimension 0, which is not the contiguous dimension 1, is not supported for sub-byte element type 'f4E2M1FN'; use an 8-bit element type instead}}
  %1 = xegpu.load_nd %0[0, 0] <{layout = #l}> : !xegpu.tensor_desc<64x16xf4E2M1FN, #l> -> vector<64x16xf4E2M1FN>
  return
}

// -----
// Lanes split the innermost dimension, so each lane must read whole bytes.
#l = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>
func.func @load_nd_sub_byte_half_byte_lane_data(%src: memref<64x64xi4>) {
  %0 = xegpu.create_nd_tdesc %src : memref<64x64xi4> -> !xegpu.tensor_desc<8x16xi4, #l>
  // expected-error@+1 {{lane_data = 1 on the contiguous dimension 1 does not cover a whole number of bytes for sub-byte element type 'i4'}}
  %1 = xegpu.load_nd %0[0, 0] <{layout = #l}> : !xegpu.tensor_desc<8x16xi4, #l> -> vector<8x16xi4>
  return
}

// -----
func.func @store_matrix_sub_byte_packed_layout(%arg0: !xegpu.mem_desc<32x64xi4>, %v: vector<32x16xi4>) {
  // expected-error@+1 {{lane_data = 2 on dimension 0, which is not the contiguous dimension 1, is not supported for sub-byte element type 'i4'; use an 8-bit element type instead}}
  xegpu.store_matrix %v, %arg0[0, 0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>}> : vector<32x16xi4>, !xegpu.mem_desc<32x64xi4>
  return
}

// -----
func.func @load_matrix_sub_byte_non_contiguous_lane_data(%arg0: !xegpu.mem_desc<32x64xi4, #xegpu.mem_layout<stride = [1, 32]>>) {
  // expected-error@+1 {{lane_data = 2 on dimension 1, which is not the contiguous dimension 0, is not supported for sub-byte element type 'i4'; use an 8-bit element type instead}}
  %data = xegpu.load_matrix %arg0[0, 0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 2]>}>
      : !xegpu.mem_desc<32x64xi4, #xegpu.mem_layout<stride = [1, 32]>> -> vector<8x32xi4>
  return
}

// -----
func.func @load_gather_sub_byte_no_contiguity(%src: ui64, %offsets: vector<16x8xindex>, %mask: vector<16x8xi1>) {
  // expected-error@+1 {{sub-byte element type 'i4' requires contiguity}}
  %1 = xegpu.load %src[%offsets], %mask : ui64, vector<16x8xindex>, vector<16x8xi1> -> vector<16x8xi4>
  return
}

// -----
func.func @load_gather_sub_byte_odd_contiguity(%src: ui64, %offsets: vector<16x9xindex>, %mask: vector<16x9xi1>) {
  // expected-error@+1 {{contiguity = 3 does not cover a whole number of bytes for sub-byte element type 'i4'}}
  %1 = xegpu.load %src[%offsets], %mask <{contiguity = 3 : i64}> : ui64, vector<16x9xindex>, vector<16x9xi1> -> vector<16x9xi4>
  return
}

// -----
func.func @store_scatter_sub_byte_layout_no_contiguity(%v: vector<16x8xi4>, %dst: ui64, %offsets: vector<16x8xindex>, %mask: vector<16x8xi1>) {
  // expected-error@+1 {{sub-byte element type 'i4' requires contiguity}}
  xegpu.store %v, %dst[%offsets], %mask <{layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 8]>}>
      : vector<16x8xi4>, ui64, vector<16x8xindex>, vector<16x8xi1>
  return
}

// -----
func.func @load_gather_sub_byte_scalar(%src: ui64, %offset: index, %mask: i1) {
  // expected-error@+1 {{scalar access is not supported for sub-byte element type 'i4'; use vector offsets with contiguity}}
  %1 = xegpu.load %src[%offset], %mask : ui64, index, i1 -> i4
  return
}

// -----
func.func @load_matrix_sub_byte_no_unit_stride(%arg0: !xegpu.mem_desc<32x64xi4, #xegpu.mem_layout<stride = [128, 2]>>) {
  // expected-error@+1 {{mem_desc has no dimension with stride 1, which is not supported for sub-byte element type 'i4'}}
  %data = xegpu.load_matrix %arg0[0, 0] : !xegpu.mem_desc<32x64xi4, #xegpu.mem_layout<stride = [128, 2]>> -> vector<2x8xi4>
  return
}

// -----
func.func @load_matrix_layout_rank_mismatch(%arg0: !xegpu.mem_desc<16x64xf16>) {
  // expected-error@+1 {{data rank (1) must match mem_desc rank (2) when a layout is present.}}
  %data = xegpu.load_matrix %arg0[8, 16] <{layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}> : !xegpu.mem_desc<16x64xf16> -> vector<16xf16>
  return
}

// -----
func.func @load_gather_sub_byte_strided_memref(%src: memref<256xi4, strided<[2]>>, %offsets: vector<16x8xindex>, %mask: vector<16x8xi1>) {
  // expected-error@+1 {{memref must have unit stride for sub-byte element type 'i4'}}
  %1 = xegpu.load %src[%offsets], %mask <{contiguity = 8 : i64}> : memref<256xi4, strided<[2]>>, vector<16x8xindex>, vector<16x8xi1> -> vector<16x8xi4>
  return
}

// -----
func.func @store_scatter_sub_byte_layout_odd_lane_data(%v: vector<1x32xi4>, %dst: ui64, %offsets: vector<1x32xindex>, %mask: vector<1x32xi1>) {
  // expected-error@+1 {{lane_data = 1 on the contiguous dimension 1 does not cover a whole number of bytes for sub-byte element type 'i4'}}
  xegpu.store %v, %dst[%offsets], %mask <{contiguity = 8 : i64, layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
      : vector<1x32xi4>, ui64, vector<1x32xindex>, vector<1x32xi1>
  return
}
