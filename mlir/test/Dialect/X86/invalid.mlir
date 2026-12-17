// RUN: mlir-opt %s -split-input-file -verify-diagnostics

func.func @avx_bcst_to_f32_packed_memory_space(%a: memref<1xbf16, 1>)
    -> vector<4xf32> {
  // expected-error @+1 {{'x86.avx.bcst_to_f32.packed' op operand #0 must be memref of bfloat16 type or 16-bit float values in the default memory space, but got 'memref<1xbf16, 1>'}}
  %0 = x86.avx.bcst_to_f32.packed %a : memref<1xbf16, 1> -> vector<4xf32>
  return %0 : vector<4xf32>
}

// -----

func.func @avx_cvt_packed_even_indexed_to_f32_memory_space(
    %a: memref<16xbf16, #gpu.address_space<workgroup>>) -> vector<8xf32> {
  // expected-error @+1 {{'x86.avx.cvt.packed.even.indexed_to_f32' op operand #0 must be memref of bfloat16 type or 16-bit float values in the default memory space}}
  %0 = x86.avx.cvt.packed.even.indexed_to_f32 %a
      : memref<16xbf16, #gpu.address_space<workgroup>> -> vector<8xf32>
  return %0 : vector<8xf32>
}

// -----

func.func @avx_cvt_packed_odd_indexed_to_f32_memory_space(
    %a: memref<16xf16, 3>) -> vector<8xf32> {
  // expected-error @+1 {{'x86.avx.cvt.packed.odd.indexed_to_f32' op operand #0 must be memref of bfloat16 type or 16-bit float values in the default memory space}}
  %0 = x86.avx.cvt.packed.odd.indexed_to_f32 %a
      : memref<16xf16, 3> -> vector<8xf32>
  return %0 : vector<8xf32>
}
