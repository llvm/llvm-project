// RUN: mlir-translate --mlir-to-llvmir --split-input-file --verify-diagnostics %s

// -----

llvm.func @mulf_invalid_sat_mode(%a : f16, %b : f16) -> f16 {
  // expected-error@+1 {{ attribute 'sat' failed to satisfy constraint: Describes the saturation mode whose value is one of {none, sat}}}
  %f1 = nvvm.mulf %a, %b sat = <satfinite> : f16
  llvm.return %f1 : f16
}

// -----

llvm.func @mulf_invalid_f64_sat_ftz(%a : f64, %b : f64) -> f64 {
  // expected-error@+1 {{FTZ and saturation are not supported for multiplications involving f64 type}}
  %f1 = nvvm.mulf %a, %b sat = <sat> ftz = true : f64
  llvm.return %f1 : f64
}

// -----

llvm.func @mulf_invalid_f16_rnd_mode(%a : f16, %b : f16) -> f16 {
  // expected-error@+1 {{only RN rounding mode is supported for f16 and vector<2xf16> multiplications}}
  %f1 = nvvm.mulf %a, %b rnd = <rm> : f16
  llvm.return %f1 : f16
}

// -----

llvm.func @mulf_invalid_v2f16_rnd_mode(%a : vector<2xf16>, %b : vector<2xf16>) -> vector<2xf16> {
  // expected-error@+1 {{only RN rounding mode is supported for f16 and vector<2xf16> multiplications}}
  %f1 = nvvm.mulf %a, %b rnd = <rm> : vector<2xf16>
  llvm.return %f1 : vector<2xf16>
}

// -----

llvm.func @mulf_invalid_bf16_rnd_mode(%a : bf16, %b : bf16) -> bf16 {
  // expected-error@+1 {{only RN rounding mode is supported for bf16 and vector<2xbf16> multiplications}}
  %f1 = nvvm.mulf %a, %b rnd = <rm> : bf16
  llvm.return %f1 : bf16
}

// -----

llvm.func @mulf_invalid_v2bf16_rnd_mode(%a : vector<2xbf16>, %b : vector<2xbf16>) -> vector<2xbf16> {
  // expected-error@+1 {{only RN rounding mode is supported for bf16 and vector<2xbf16> multiplications}}
  %f1 = nvvm.mulf %a, %b rnd = <rm> : vector<2xbf16>
  llvm.return %f1 : vector<2xbf16>
}

// -----

llvm.func @mulf_invalid_bf16_sat_ftz(%a : bf16, %b : bf16) -> bf16 {
  // expected-error@+1 {{FTZ and saturation are not supported for bf16 and vector<2xbf16> multiplications}}
  %f1 = nvvm.mulf %a, %b sat = <sat> ftz = true : bf16
  llvm.return %f1 : bf16
}

// -----

llvm.func @mulf_invalid_mismatched_types(%a : f32, %b : f16) -> f32 {
  // expected-error@+1 {{requires the same type for all operands and results}}
  %f1 = "nvvm.mulf"(%a, %b) : (f32, f16) -> f32
  llvm.return %f1 : f32
}

// -----

llvm.func @mulf_invalid_contractable_rnd_mode(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{only RN rounding mode is supported for contractable multiplications}}
  %f1 = nvvm.mulf %a, %b rnd = <rz> ftz = true contractable = true : f32
  llvm.return %f1 : f32
}

// -----

llvm.func @mulf_invalid_contractable_no_ftz(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{FTZ is required for contractable multiplications}}
  %f1 = nvvm.mulf %a, %b contractable = true : f32
  llvm.return %f1 : f32
}

// -----

llvm.func @mulf_invalid_contractable_sat(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{saturation is not supported for contractable multiplications}}
  %f1 = nvvm.mulf %a, %b sat = <sat> ftz = true contractable = true : f32
  llvm.return %f1 : f32
}
