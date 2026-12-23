// RUN: mlir-opt %s -split-input-file -verify-diagnostics

func.func @broadcast_non_default_space(%a: memref<1xbf16, 1>) -> vector<4xf32> {
  // expected-error@+1 {{in the default memory space}}
  %v = x86.avx.bcst_to_f32.packed %a : memref<1xbf16, 1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----

func.func @convert_even_non_default_space(%a: memref<8xbf16, 1>) -> vector<4xf32> {
  // expected-error@+1 {{in the default memory space}}
  %v = x86.avx.cvt.packed.even.indexed_to_f32 %a : memref<8xbf16, 1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----

func.func @convert_odd_non_default_space(%a: memref<8xbf16, 1>) -> vector<4xf32> {
  // expected-error@+1 {{in the default memory space}}
  %v = x86.avx.cvt.packed.odd.indexed_to_f32 %a : memref<8xbf16, 1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----

func.func @avx_rsqrt_2d(%a: vector<2x4xf32>) -> vector<2x4xf32> {
  // expected-error@+1 {{'x86.avx.rsqrt' op operand #0 must be fixed-length vector of 32-bit float values of length 8 of ranks 1, but got 'vector<2x4xf32>'}}
  %0 = x86.avx.rsqrt %a : vector<2x4xf32>
  return %0 : vector<2x4xf32>
}

// -----

func.func @avx_rsqrt_scalable(%a: vector<[8]xf32>) -> vector<[8]xf32> {
  // expected-error@+1 {{'x86.avx.rsqrt' op operand #0 must be fixed-length vector of 32-bit float values of length 8 of ranks 1, but got 'vector<[8]xf32>'}}
  %0 = x86.avx.rsqrt %a : vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// -----

func.func @avx_intr_dot_2d(%a: vector<2x4xf32>, %b: vector<2x4xf32>) -> vector<2x4xf32> {
  // expected-error@+1 {{'x86.avx.intr.dot' op operand #0 must be fixed-length vector of 32-bit float values of length 8 of ranks 1, but got 'vector<2x4xf32>'}}
  %0 = x86.avx.intr.dot %a, %b : vector<2x4xf32>
  return %0 : vector<2x4xf32>
}

// -----

func.func @avx_intr_dot_scalable(%a: vector<[8]xf32>, %b: vector<[8]xf32>) -> vector<[8]xf32> {
  // expected-error@+1 {{'x86.avx.intr.dot' op operand #0 must be fixed-length vector of 32-bit float values of length 8 of ranks 1, but got 'vector<[8]xf32>'}}
  %0 = x86.avx.intr.dot %a, %b : vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// -----

func.func @avx512_cvt_packed_f32_to_bf16_2d(%a: vector<2x4xf32>) -> vector<2x4xbf16> {
  // expected-error@+1 {{'x86.avx512.cvt.packed.f32_to_bf16' op operand #0 must be fixed-length vector of 32-bit float values of length 8/16 of ranks 1, but got 'vector<2x4xf32>'}}
  %0 = x86.avx512.cvt.packed.f32_to_bf16 %a : vector<2x4xf32> -> vector<2x4xbf16>
  return %0 : vector<2x4xbf16>
}

// -----

func.func @avx512_cvt_packed_f32_to_bf16_scalable(%a: vector<[8]xf32>) -> vector<[8]xbf16> {
  // expected-error@+1 {{'x86.avx512.cvt.packed.f32_to_bf16' op operand #0 must be fixed-length vector of 32-bit float values of length 8/16 of ranks 1, but got 'vector<[8]xf32>'}}
  %0 = x86.avx512.cvt.packed.f32_to_bf16 %a : vector<[8]xf32> -> vector<[8]xbf16>
  return %0 : vector<[8]xbf16>
}

// -----

func.func @avx512_mask_compress_2d(%k: vector<2x8xi1>, %a: vector<2x8xf32>) -> vector<2x8xf32> {
  // expected-error@+1 {{custom op 'x86.avx512.mask.compress' 'dst' must be fixed-length vector of 32-bit float or 32-bit signless integer or 64-bit float or 64-bit signless integer values of length 16/8 of ranks 1, but got 'vector<2x8xf32>'}}
  %0 = x86.avx512.mask.compress %k, %a : vector<2x8xf32>
  return %0 : vector<2x8xf32>
}

// -----

func.func @avx512_mask_rndscale_scalable(%a: vector<[16]xf32>, %k: i32, %imm: i16, %r: i32) -> vector<[16]xf32> {
  // expected-error@+1 {{custom op 'x86.avx512.mask.rndscale' 'dst' must be fixed-length vector of 32-bit float or 64-bit float values of length 16/8 of ranks 1, but got 'vector<[16]xf32>'}}
  %0 = x86.avx512.mask.rndscale %a, %k, %a, %imm, %r : vector<[16]xf32>
  return %0 : vector<[16]xf32>
}

// -----

func.func @avx512_mask_scalef_2d(%a: vector<2x8xf32>, %k: i16, %r: i32) -> vector<2x8xf32> {
  // expected-error@+1 {{custom op 'x86.avx512.mask.scalef' 'dst' must be fixed-length vector of 32-bit float or 64-bit float values of length 16/8 of ranks 1, but got 'vector<2x8xf32>'}}
  %0 = x86.avx512.mask.scalef %a, %a, %a, %k, %r : vector<2x8xf32>
  return %0 : vector<2x8xf32>
}

// -----

func.func @avx512_vp2intersect_scalable(%a: vector<[16]xi32>) -> (vector<[16]xi1>, vector<[16]xi1>) {
  // expected-error@+1 {{custom op 'x86.avx512.vp2intersect' 'a' must be fixed-length vector of 32-bit signless integer or 64-bit signless integer values of length 16/8 of ranks 1, but got 'vector<[16]xi32>'}}
  %0, %1 = x86.avx512.vp2intersect %a, %a : vector<[16]xi32>
  return %0, %1 : vector<[16]xi1>, vector<[16]xi1>
}

// -----

func.func @avx512_dot_2d(%src: vector<2x4xf32>, %a: vector<2x8xbf16>, %b: vector<2x8xbf16>) -> vector<2x4xf32> {
  // expected-error@+1 {{'x86.avx512.dot' op operand #0 must be fixed-length vector of 32-bit float values of length 4/8/16 of ranks 1, but got 'vector<2x4xf32>'}}
  %0 = x86.avx512.dot %src, %a, %b : vector<2x8xbf16> -> vector<2x4xf32>
  return %0 : vector<2x4xf32>
}

// -----

func.func @avx10_dot_i8_scalable(%w: vector<[16]xi32>, %a: vector<[64]xi8>, %b: vector<[64]xi8>) -> vector<[16]xi32> {
  // expected-error@+1 {{'x86.avx10.dot.i8' op operand #0 must be fixed-length vector of 32-bit signless integer values of length 16 of ranks 1, but got 'vector<[16]xi32>'}}
  %0 = x86.avx10.dot.i8 %w, %a, %b : vector<[64]xi8> -> vector<[16]xi32>
  return %0 : vector<[16]xi32>
}

// -----

func.func @avx_dot_i8_2d(%w: vector<2x4xi32>, %a: vector<4x8xi8>, %b: vector<4x8xi8>) -> vector<2x4xi32> {
  // expected-error@+1 {{'x86.avx.dot.i8' op operand #0 must be fixed-length vector of 32-bit signless integer values of length 4/8 of ranks 1, but got 'vector<2x4xi32>'}}
  %0 = x86.avx.dot.i8 %w, %a, %b : vector<4x8xi8> -> vector<2x4xi32>
  return %0 : vector<2x4xi32>
}

// -----

func.func @avx_bcst_to_f32_packed_2d(%a: memref<1xbf16>) -> vector<2x4xf32> {
  // expected-error@+1 {{'x86.avx.bcst_to_f32.packed' op result #0 must be fixed-length vector of 32-bit float values of length 4/8 of ranks 1, but got 'vector<2x4xf32>'}}
  %0 = x86.avx.bcst_to_f32.packed %a : memref<1xbf16> -> vector<2x4xf32>
  return %0 : vector<2x4xf32>
}

// -----

func.func @avx_cvt_packed_even_indexed_to_f32_scalable(%a: memref<16xbf16>) -> vector<[8]xf32> {
  // expected-error@+1 {{'x86.avx.cvt.packed.even.indexed_to_f32' op result #0 must be fixed-length vector of 32-bit float values of length 4/8 of ranks 1, but got 'vector<[8]xf32>'}}
  %0 = x86.avx.cvt.packed.even.indexed_to_f32 %a : memref<16xbf16> -> vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// -----

func.func @avx_cvt_packed_odd_indexed_to_f32_2d(%a: memref<16xf16>) -> vector<2x4xf32> {
  // expected-error@+1 {{'x86.avx.cvt.packed.odd.indexed_to_f32' op result #0 must be fixed-length vector of 32-bit float values of length 4/8 of ranks 1, but got 'vector<2x4xf32>'}}
  %0 = x86.avx.cvt.packed.odd.indexed_to_f32 %a : memref<16xf16> -> vector<2x4xf32>
  return %0 : vector<2x4xf32>
}
