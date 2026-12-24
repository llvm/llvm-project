// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// -----

llvm.func @nvvm_cvt_f32x2_to_f16x2_invalid_rounding(%a : f32, %b : f32) {
  // expected-error @below {{'rnd' must be rn, rz, or rs, but got 'rnd' = rm}}
  %res = nvvm.convert.f32x2.to.f16x2 %a, %b rnd = <rm> : vector<2xf16>
  llvm.return
}

// -----

llvm.func @nvvm_cvt_f32x2_to_f16x2_invalid_rbits_1(%a : f32, %b : f32) {
  // expected-error @below {{'random_bits' must be present when 'rnd' is rs}}
  %res = nvvm.convert.f32x2.to.f16x2 %a, %b rnd = <rs> : vector<2xf16>
  llvm.return
}

// -----

llvm.func @nvvm_cvt_f32x2_to_f16x2_invalid_rbits_2(%a : f32, %b : f32, %rbits : i32) {
  // expected-error @below {{'rnd' must be rs when 'random_bits' is present, but got 'rnd' = rn}}
  %res = nvvm.convert.f32x2.to.f16x2 %a, %b random_bits = %rbits rnd = <rn> : vector<2xf16>
  llvm.return
}

// -----

llvm.func @nvvm_cvt_f32x2_to_f16x2_invalid_pzo(%a : f32, %b : f32, %rbits : i32) {
  // expected-error @below {{'pzo' must not be set when 'rnd' is rs}}
  %res = nvvm.convert.f32x2.to.f16x2 %a, %b random_bits = %rbits rnd = <rs> pzo = true : vector<2xf16>
  llvm.return
}

// -----

llvm.func @nvvm_cvt_f32x2_to_bf16x2_invalid_rounding(%a : f32, %b : f32) {
  // expected-error @below {{'rnd' must be rn, rz, or rs, but got 'rnd' = rm}}
  %res = nvvm.convert.f32x2.to.bf16x2 %a, %b rnd = <rm> : vector<2xbf16>
  llvm.return
}

// -----

llvm.func @nvvm_cvt_f32x2_to_bf16x2_invalid_rbits_1(%a : f32, %b : f32) {
  // expected-error @below {{'random_bits' must be present when 'rnd' is rs}}
  %res = nvvm.convert.f32x2.to.bf16x2 %a, %b rnd = <rs> : vector<2xbf16>
  llvm.return
}

llvm.func @nvvm_cvt_f32x2_to_bf16x2_invalid_rbits_2(%a : f32, %b : f32, %rbits : i32) {
  // expected-error @below {{'rnd' must be rs when 'random_bits' is present, but got 'rnd' = rn}}
  %res = nvvm.convert.f32x2.to.bf16x2 %a, %b random_bits = %rbits rnd = <rn> : vector<2xbf16>
  llvm.return
}

// -----

llvm.func @nvvm_cvt_f32x2_to_bf16x2_invalid_pzo(%a : f32, %b : f32, %rbits : i32) {
  // expected-error @below {{'pzo' must not be set when 'rnd' is rs}}
  %res = nvvm.convert.f32x2.to.bf16x2 %a, %b random_bits = %rbits rnd = <rs> pzo = true : vector<2xbf16>
  llvm.return
}
