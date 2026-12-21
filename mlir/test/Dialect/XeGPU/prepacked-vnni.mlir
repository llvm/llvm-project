// RUN: mlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s

!panel = !xegpu.tensor_desc<32x64xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
!half = !xegpu.tensor_desc<16x16xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>

// CHECK-LABEL: func.func @valid_tiles
// CHECK-SAME: #xegpu.block_tdesc_attr<prepacked_vnni = true>
func.func @valid_tiles(%panels: !panel, %half: !half, %k: index) {
  %0 = xegpu.load_nd %panels[0, 32] <{layout = #xegpu.layout<inst_data = [32, 32]>}> : !panel -> vector<32x64xbf16>
  %1 = xegpu.load_nd %panels[16, 16] <{layout = #xegpu.layout<inst_data = [16, 16]>}> : !panel -> vector<32x64xbf16>
  %2 = xegpu.load_nd %half[2, 16] <{layout = #xegpu.layout<inst_data = [16, 16]>}> : !half -> vector<16x16xbf16>
  %3 = xegpu.load_nd %panels[%k, 0] : !panel -> vector<32x64xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x64xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @short_two_bands(%desc: !desc) {
  // expected-error @+1 {{inst_data [16, 32] must map to one physical rectangle}}
  %0 = xegpu.load_nd %desc[0, 0] <{layout = #xegpu.layout<inst_data = [16, 32]>}> : !desc -> vector<32x64xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x64xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @wide_tile(%desc: !desc) {
  // expected-error @+1 {{inst_data [32, 64] must map to one physical rectangle}}
  %0 = xegpu.load_nd %desc[0, 0] <{layout = #xegpu.layout<inst_data = [32, 64]>}> : !desc -> vector<32x64xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x64xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @partial_pair(%desc: !desc) {
  // expected-error @+1 {{inst_data [1, 16] must map to one physical rectangle}}
  %0 = xegpu.load_nd %desc[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16]>}> : !desc -> vector<32x64xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x64xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @partial_band(%desc: !desc) {
  // expected-error @+1 {{inst_data [32, 8] must map to one physical rectangle}}
  %0 = xegpu.load_nd %desc[0, 0] <{layout = #xegpu.layout<inst_data = [32, 8]>}> : !desc -> vector<32x64xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @crossing_panel(%desc: !desc) {
  // expected-error @+1 {{prepacked_vnni K offset misaligns a dword or crosses a panel boundary}}
  %0 = xegpu.load_nd %desc[2, 0] <{layout = #xegpu.layout<inst_data = [16, 16]>}> : !desc -> vector<32x32xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @unaligned_k(%desc: !desc) {
  // expected-error @+1 {{prepacked_vnni K offset misaligns a dword or crosses a panel boundary}}
  %0 = xegpu.load_nd %desc[1, 0] <{layout = #xegpu.layout<inst_data = [16, 16]>}> : !desc -> vector<32x32xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @unaligned_n(%desc: !desc) {
  // expected-error @+1 {{prepacked_vnni N offset must align to the instruction width}}
  %0 = xegpu.load_nd %desc[0, 16] <{layout = #xegpu.layout<inst_data = [32, 32]>}> : !desc -> vector<32x32xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @packed_flag(%desc: !desc, %value: vector<32x32xbf16>) {
  // expected-error @+1 {{prepacked_vnni cannot be combined with packed or transpose}}
  %0 = xegpu.load_nd %desc[0, 0] <{packed}> : !desc -> vector<32x16x2xbf16>
  return
}

// -----

!desc = !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @prefetch(%desc: !desc, %value: vector<32x32xbf16>) {
  // expected-error @+1 {{prefetch requires a plain descriptor}}
  xegpu.prefetch_nd %desc[0, 0] : !desc
  return
}

// -----

!desc = !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @store(%desc: !desc, %value: vector<32x32xbf16>) {
  // expected-error @+1 {{storing to a prepacked_vnni descriptor is unsupported}}
  xegpu.store_nd %value, %desc[0, 0] : vector<32x32xbf16>, !desc
  return
}

// -----

// expected-error @+1 {{prepacked_vnni requires a rank-2 bf16, fp8, or fp4 descriptor}}
func.func private @invalid_element_type(!xegpu.tensor_desc<32x32xf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>)

// -----

// expected-error @+1 {{prepacked_vnni requires array_length = 1}}
func.func private @invalid_array_length(!xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<array_length = 2, prepacked_vnni = true>>)

// -----

func.func @partial_surface(%src: memref<32x48xbf16>) {
  // expected-error @+1 {{prepacked_vnni surface dimensions must be multiples of 32}}
  %0 = xegpu.create_nd_tdesc %src : memref<32x48xbf16> -> !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
  return
}

// -----

func.func @nonunit_stride(%src: memref<32x64xbf16, strided<[128, 2]>>) {
  // expected-error @+1 {{prepacked_vnni requires a unit inner stride}}
  %0 = xegpu.create_nd_tdesc %src : memref<32x64xbf16, strided<[128, 2]>> -> !xegpu.tensor_desc<32x32xbf16, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
  return
}

// -----

func.func @partial_fp8_surface(%src: memref<32x96xf8E5M2>) {
  // expected-error @+1 {{prepacked_vnni surface dimensions must be multiples of 32 and 64}}
  %0 = xegpu.create_nd_tdesc %src : memref<32x96xf8E5M2> -> !xegpu.tensor_desc<32x64xf8E5M2, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
  return
}

// -----

!desc = !xegpu.tensor_desc<16x16xf8E5M2, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @unaligned_fp8_k(%desc: !desc) {
  // expected-error @+1 {{prepacked_vnni K offset misaligns a dword or crosses a panel boundary}}
  %0 = xegpu.load_nd %desc[2, 0] <{layout = #xegpu.layout<inst_data = [16, 16]>}> : !desc -> vector<16x16xf8E5M2>
  return
}

// -----

// expected-error @+1 {{prepacked_vnni requires array_length = 1}}
func.func private @three_fp8_bands(!xegpu.tensor_desc<32x16xf8E4M3FN, #xegpu.block_tdesc_attr<array_length = 3, prepacked_vnni = true>>)

// -----

!desc = !xegpu.tensor_desc<32x32xf8E4M3FN, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
func.func @unaligned_fp8_band_pair(%desc: !desc) {
  // expected-error @+1 {{prepacked_vnni N offset must align to the instruction width}}
  %0 = xegpu.load_nd %desc[0, 16] <{layout = #xegpu.layout<inst_data = [32, 32]>}> : !desc -> vector<32x32xf8E4M3FN>
  return
}

// -----

func.func @prepacked_fp4_offset(%src: memref<64x64xf4E2M1FN, strided<[64, 1], offset: 2>>) {
  // expected-error @+1 {{prepacked FP4 requires a zero-offset memref}}
  %0 = xegpu.create_nd_tdesc %src : memref<64x64xf4E2M1FN, strided<[64, 1], offset: 2>> -> !xegpu.tensor_desc<64x64xf4E2M1FN, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
  return
}

// -----

// expected-error @+1 {{prepacked_vnni requires array_length = 1 or whole N16 bands within one panel}}
func.func private @bad_prepacked_fp4_height(!xegpu.tensor_desc<32x16xf4E2M1FN, #xegpu.block_tdesc_attr<array_length = 4, prepacked_vnni = true>>)
