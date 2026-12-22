// RUN: mlir-opt -split-input-file -verify-diagnostics %s

func.func @addf_operand_type_mismatch(%a : f32, %b : f16) {
  // expected-error @+1 {{'nvgpu.addf' op requires the same type for all operands and results}}
  %r = "nvgpu.addf"(%a, %b) : (f32, f16) -> f32
  return
}

// -----

func.func @addf_result_type_mismatch(%a : vector<4xf32>, %b : vector<4xf32>) {
  // expected-error @+1 {{'nvgpu.addf' op requires the same type for all operands and results}}
  %r = "nvgpu.addf"(%a, %b) : (vector<4xf32>, vector<4xf32>) -> vector<2x2xf32>
  return
}

// -----

func.func @addf_integer(%a : i32) {
  // expected-error @+1 {{'nvgpu.addf' op operand #0 must be 16-bit float or bfloat16 type or 32-bit float or 64-bit float or fixed-length vector of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values, but got 'i32'}}
  %r = nvgpu.addf %a, %a : i32
  return
}

// -----

func.func @addf_f8(%a : vector<4xf8E4M3FN>) {
  // expected-error @+1 {{'nvgpu.addf' op operand #0 must be 16-bit float or bfloat16 type or 32-bit float or 64-bit float or fixed-length vector of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values, but got 'vector<4xf8E4M3FN>'}}
  %r = nvgpu.addf %a, %a : vector<4xf8E4M3FN>
  return
}

// -----

func.func @addf_rank0_vector(%a : vector<f32>) {
  // expected-error @+1 {{'nvgpu.addf' op operand #0 must be 16-bit float or bfloat16 type or 32-bit float or 64-bit float or fixed-length vector of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values, but got 'vector<f32>'}}
  %r = nvgpu.addf %a, %a : vector<f32>
  return
}

// -----

func.func @addf_scalable_vector(%a : vector<[4]xf32>) {
  // expected-error @+1 {{'nvgpu.addf' op operand #0 must be 16-bit float or bfloat16 type or 32-bit float or 64-bit float or fixed-length vector of 16-bit float or bfloat16 type or 32-bit float or 64-bit float values, but got 'vector<[4]xf32>'}}
  %r = nvgpu.addf %a, %a : vector<[4]xf32>
  return
}

// -----

func.func @addf_rna_rounding(%a : f32) {
  // expected-error @+1 {{'nvgpu.addf' op attribute 'rnd' failed to satisfy constraint: NVVM FPRoundingMode kind whose value is one of}}
  %r = nvgpu.addf %a, %a <{rnd = #nvvm.fp_rnd_mode<rna>}> : f32
  return
}

// -----

func.func @addf_satfinite(%a : f32) {
  // expected-error @+1 {{'nvgpu.addf' op attribute 'sat' failed to satisfy constraint: Describes the saturation mode whose value is one of}}
  %r = nvgpu.addf %a, %a <{sat = #nvvm.sat_mode<satfinite>}> : f32
  return
}

// -----

func.func @addf_f16_rz(%a : vector<4xf16>) {
  // expected-error @+1 {{'nvgpu.addf' op only RN rounding mode is supported for 'f16', but got #nvvm.fp_rnd_mode<rz>}}
  %r = nvgpu.addf %a, %a <{rnd = #nvvm.fp_rnd_mode<rz>}> : vector<4xf16>
  return
}

// -----

func.func @addf_bf16_rm(%a : bf16) {
  // expected-error @+1 {{'nvgpu.addf' op only RN rounding mode is supported for 'bf16', but got #nvvm.fp_rnd_mode<rm>}}
  %r = nvgpu.addf %a, %a <{rnd = #nvvm.fp_rnd_mode<rm>}> : bf16
  return
}

// -----

func.func @addf_bf16_sat(%a : vector<2x2xbf16>) {
  // expected-error @+1 {{'nvgpu.addf' op ftz and saturation are not supported for bf16}}
  %r = nvgpu.addf %a, %a <{sat = #nvvm.sat_mode<sat>}> : vector<2x2xbf16>
  return
}

// -----

func.func @addf_f64_ftz(%a : f64) {
  // expected-error @+1 {{'nvgpu.addf' op ftz and saturation are not supported for f64}}
  %r = nvgpu.addf %a, %a <{ftz = true}> : f64
  return
}
