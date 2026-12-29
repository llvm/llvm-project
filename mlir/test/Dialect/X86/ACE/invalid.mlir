// RUN: mlir-opt %s -split-input-file -verify-diagnostics

func.func @block_scale_init_operand(%arg0: i32) {
  // expected-error@+1 {{'x86.ace.block_scale_init' op requires zero operands}}
  "x86.ace.block_scale_init"(%arg0) : (i32) -> ()
  return
}

// -----

func.func @block_scale_init_result() {
  // expected-error@+1 {{'x86.ace.block_scale_init' op requires zero results}}
  %0 = "x86.ace.block_scale_init"() : () -> i32
  return
}

// -----

func.func @mulf_acc_tile_rows(%lhs: vector<32xbf16>, %rhs: vector<32xbf16>,
    %acc: !x86.amx.tile<8x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected an ACE tile of 16 rows x 64 bytes, got 8 rows x 64 bytes}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<8x16xf32>
  return
}

// -----

func.func @mulf_acc_tile_row_bytes(%lhs: vector<32xbf16>, %rhs: vector<32xbf16>,
    %acc: !x86.amx.tile<16x8xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected an ACE tile of 16 rows x 64 bytes, got 16 rows x 32 bytes}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x8xf32>
  return
}

// -----

func.func @mulf_acc_type(%lhs: vector<32xbf16>, %rhs: vector<32xbf16>,
    %acc: !x86.amx.tile<16x16xi32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op operand #2 must be tile of 32-bit float values}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xi32>
  return
}

// -----

func.func @mulf_mixed_bf16_fp8(%lhs: vector<32xbf16>, %rhs: vector<64xf8E5M2>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected both input vectors to be BF16}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<32xbf16>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_bf16_vector_length(%lhs: vector<64xbf16>, %rhs: vector<64xbf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected 32-element BF16 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<64xbf16>, vector<64xbf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_bf16_with_scale_sel(%lhs: vector<32xbf16>, %rhs: vector<32xbf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op unexpected scale groups for BF16 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(0, 0)
    : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_mixed_f16_bf16(%lhs: vector<32xf16>, %rhs: vector<32xbf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected both input vectors to be F16}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<32xf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_f16_vector_length(%lhs: vector<16xf16>, %rhs: vector<16xf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected 32-element F16 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<16xf16>, vector<16xf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_f16_with_scale_sel(%lhs: vector<32xf16>, %rhs: vector<32xf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op unexpected scale groups for F16 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(0, 0)
    : vector<32xf16>, vector<32xf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_mixed_f32_f8(%lhs: vector<16xf32>, %rhs: vector<64xf8E5M2>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected both input vectors to be F32}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<16xf32>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_f32_vector_length(%lhs: vector<32xf32>, %rhs: vector<32xf32>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected 16-element F32 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<32xf32>, vector<32xf32>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_f32_with_scale_sel(%lhs: vector<16xf32>, %rhs: vector<16xf32>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op unexpected scale groups for F32 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(0, 0)
    : vector<16xf32>, vector<16xf32>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_bf16_with_rounding(%lhs: vector<32xbf16>, %rhs: vector<32xbf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op unexpected rounding for non-F32 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc rounding(8)
    : vector<32xbf16>, vector<32xbf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_f16_with_rounding(%lhs: vector<32xf16>, %rhs: vector<32xf16>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op unexpected rounding for non-F32 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc rounding(8)
    : vector<32xf16>, vector<32xf16>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_fp8_with_rounding(%lhs: vector<64xf8E5M2>, %rhs: vector<64xf8E5M2>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op unexpected rounding for non-F32 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(0, 0) rounding(8)
    : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_f32_rounding_range(%lhs: vector<16xf32>, %rhs: vector<16xf32>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op attribute 'rounding' failed to satisfy constraint}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc rounding(4)
    : vector<16xf32>, vector<16xf32>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_fp8_vector_length(%lhs: vector<32xf8E4M3FN>, %rhs: vector<32xf8E4M3FN>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected 64-element FP8 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(0, 0)
    : vector<32xf8E4M3FN>, vector<32xf8E4M3FN>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_fp8_without_scale_sel(%lhs: vector<64xf8E5M2>, %rhs: vector<64xf8E4M3FN>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected lhs and rhs scale groups for FP8 input vectors}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc
    : vector<64xf8E5M2>, vector<64xf8E4M3FN>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_fp8_only_lhs_scale_group(%lhs: vector<64xf8E5M2>, %rhs: vector<64xf8E5M2>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op expected lhs and rhs scale groups for FP8 input vectors}}
  %0 = "x86.ace.tile_mulf"(%lhs, %rhs, %acc) <{lhsScaleGroup = 0 : i8}>
    : (vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>) -> !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_lhs_scale_group_range(%lhs: vector<64xf8E5M2>, %rhs: vector<64xf8E5M2>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op attribute 'lhsScaleGroup' failed to satisfy constraint}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(4, 0)
    : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_rhs_scale_group_range(%lhs: vector<64xf8E5M2>, %rhs: vector<64xf8E5M2>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_mulf' op attribute 'rhsScaleGroup' failed to satisfy constraint}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc scale_sel(0, 4)
    : vector<64xf8E5M2>, vector<64xf8E5M2>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @muli_acc_tile_rows(%lhs: vector<64xi8>, %rhs: vector<64xi8>,
    %acc: !x86.amx.tile<4x16xi32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op expected an ACE tile of 16 rows x 64 bytes, got 4 rows x 64 bytes}}
  %0 = x86.ace.tile_muli %lhs, %rhs, %acc
    : vector<64xi8>, vector<64xi8>, !x86.amx.tile<4x16xi32>
  return
}

// -----

func.func @muli_scaled_acc_tile_row_bytes(%lhs: vector<64xi8>, %rhs: vector<64xi8>,
    %acc: !x86.amx.tile<16x4xf32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op expected an ACE tile of 16 rows x 64 bytes, got 16 rows x 16 bytes}}
  %0 = x86.ace.tile_muli %lhs, %rhs, %acc scale_sel(0, 0)
    : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x4xf32>
  return
}

// -----

func.func @muli_acc_type(%lhs: vector<64xi8>, %rhs: vector<64xi8>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op expected an I32 accumulator without scale groups}}
  %0 = x86.ace.tile_muli %lhs, %rhs, %acc
    : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @muli_scaled_acc_type(%lhs: vector<64xi8>, %rhs: vector<64xi8>,
    %acc: !x86.amx.tile<16x16xi32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op expected an F32 accumulator with scale groups}}
  %0 = x86.ace.tile_muli %lhs, %rhs, %acc scale_sel(0, 0)
    : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xi32>
  return
}

// -----

func.func @muli_scaled_zext(%lhs: vector<64xi8>, %rhs: vector<64xi8>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op unexpected zext with scale groups}}
  %0 = x86.ace.tile_muli %lhs zext, %rhs, %acc scale_sel(0, 0)
    : vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @muli_only_rhs_scale_group(%lhs: vector<64xi8>, %rhs: vector<64xi8>,
    %acc: !x86.amx.tile<16x16xf32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op expected both lhs and rhs scale groups}}
  %0 = "x86.ace.tile_muli"(%lhs, %rhs, %acc) <{rhsScaleGroup = 1 : i8}>
    : (vector<64xi8>, vector<64xi8>, !x86.amx.tile<16x16xf32>) -> !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @muli_vector_length(%lhs: vector<32xi8>, %rhs: vector<32xi8>,
    %acc: !x86.amx.tile<16x16xi32>) {
  // expected-error@+1 {{'x86.ace.tile_muli' op operand #0 must be fixed-length vector of 8-bit signless integer values of length 64 of ranks 1}}
  %0 = x86.ace.tile_muli %lhs zext, %rhs, %acc
    : vector<32xi8>, vector<32xi8>, !x86.amx.tile<16x16xi32>
  return
}

// -----

func.func @ace_tile_mulf_2d(%lhs: vector<2x16xbf16>, %rhs: vector<2x16xbf16>, %acc: !x86.amx.tile<16x16xf32>) -> !x86.amx.tile<16x16xf32> {
  // expected-error@+1 {{'x86.ace.tile_mulf' op operand #0 must be fixed-length vector of 32-bit float or bfloat16 type or 16-bit float or f8E5M2 type or f8E4M3FN type values of length 16/32/64 of ranks 1, but got 'vector<2x16xbf16>'}}
  %0 = x86.ace.tile_mulf %lhs, %rhs, %acc : vector<2x16xbf16>, vector<2x16xbf16>, !x86.amx.tile<16x16xf32>
  return %0 : !x86.amx.tile<16x16xf32>
}

// -----

func.func @ace_tile_muli_scalable(%lhs: vector<[64]xi8>, %rhs: vector<[64]xi8>, %acc: !x86.amx.tile<16x16xi32>) -> !x86.amx.tile<16x16xi32> {
  // expected-error@+1 {{'x86.ace.tile_muli' op operand #0 must be fixed-length vector of 8-bit signless integer values of length 64 of ranks 1, but got 'vector<[64]xi8>'}}
  %0 = x86.ace.tile_muli %lhs, %rhs, %acc : vector<[64]xi8>, vector<[64]xi8>, !x86.amx.tile<16x16xi32>
  return %0 : !x86.amx.tile<16x16xi32>
}
