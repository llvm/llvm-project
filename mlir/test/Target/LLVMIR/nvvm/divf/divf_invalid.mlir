// RUN: mlir-translate --mlir-to-llvmir --split-input-file --verify-diagnostics %s

// -----

// Rounded form: rnd cannot be None.
llvm.func @divf_invalid_no_rnd(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{'rnd' must not be none when 'approx' is not set and 'full' is not set}}
  %0 = nvvm.divf %a, %b rnd = <none> : f32
  llvm.return %0 : f32
}

// -----

// Rounded f64: FTZ not supported.
llvm.func @divf_invalid_f64_ftz(%a : f64, %b : f64) -> f64 {
  // expected-error@+1 {{'ftz' must not be set when the type of 'res' is 64-bit float}}
  %0 = nvvm.divf %a, %b rnd = <rn> ftz = true : f64
  llvm.return %0 : f64
}

// -----

// approx and full are mutually exclusive.
llvm.func @divf_invalid_approx_and_full(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{'full' must not be set when 'approx' is set}}
  %0 = nvvm.divf %a, %b approx = true full = true : f32
  llvm.return %0 : f32
}

// -----

// approx is f32-only.
llvm.func @divf_invalid_approx_f64(%a : f64, %b : f64) -> f64 {
  // expected-error@+1 {{the type of 'res' must be 32-bit float when 'approx' is set or 'full' is set, but got 'res' of type 'f64'}}
  %0 = nvvm.divf %a, %b approx = true : f64
  llvm.return %0 : f64
}

// -----

// full is f32-only.
llvm.func @divf_invalid_full_f64(%a : f64, %b : f64) -> f64 {
  // expected-error@+1 {{the type of 'res' must be 32-bit float when 'approx' is set or 'full' is set, but got 'res' of type 'f64'}}
  %0 = nvvm.divf %a, %b full = true : f64
  llvm.return %0 : f64
}

// -----

// approx does not accept a rounding mode.
llvm.func @divf_invalid_approx_with_rnd(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{'rnd' must be none when 'approx' is set or 'full' is set, but got 'rnd' = rn}}
  %0 = nvvm.divf %a, %b rnd = <rn> approx = true : f32
  llvm.return %0 : f32
}

// -----

// full does not accept a rounding mode.
llvm.func @divf_invalid_full_with_rnd(%a : f32, %b : f32) -> f32 {
  // expected-error@+1 {{'rnd' must be none when 'approx' is set or 'full' is set, but got 'rnd' = rn}}
  %0 = nvvm.divf %a, %b rnd = <rn> full = true : f32
  llvm.return %0 : f32
}
