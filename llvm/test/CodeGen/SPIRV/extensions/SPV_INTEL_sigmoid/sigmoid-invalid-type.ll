; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_sigmoid,+SPV_KHR_bfloat16 %s -o /dev/null 2>&1 | FileCheck %s

; CHECK: in function test_double {{.*}}: OpFSigmoidINTEL requires a scalar or vector of 16-bit or 32-bit floating-point type (excluding bfloat16)
; CHECK: in function test_double_vec {{.*}}: OpFSigmoidINTEL requires a scalar or vector of 16-bit or 32-bit floating-point type (excluding bfloat16)
; CHECK: in function test_bfloat {{.*}}: OpFSigmoidINTEL requires a scalar or vector of 16-bit or 32-bit floating-point type (excluding bfloat16)
; CHECK: in function test_int {{.*}}: OpFSigmoidINTEL requires a scalar or vector of 16-bit or 32-bit floating-point type (excluding bfloat16)
; CHECK: in function test_bool {{.*}}: OpFSigmoidINTEL requires a scalar or vector of 16-bit or 32-bit floating-point type (excluding bfloat16)
; CHECK: in function test_mismatch_component {{.*}}: OpFSigmoidINTEL requires the operand type to be the same as the result type
; CHECK: in function test_mismatch_count {{.*}}: OpFSigmoidINTEL requires the operand type to be the same as the result type

define spir_func void @test_double(double %a) {
  %1 = call spir_func double @_Z21__spirv_FSigmoidINTELd(double %a)
  ret void
}

define spir_func void @test_double_vec(<2 x double> %a) {
  %1 = call spir_func <2 x double> @_Z21__spirv_FSigmoidINTELDv2_d(<2 x double> %a)
  ret void
}

define spir_func void @test_bfloat(bfloat %a) {
  %1 = call spir_func bfloat @_Z21__spirv_FSigmoidINTELDF16b(bfloat %a)
  ret void
}

define spir_func void @test_int(i32 %a) {
  %1 = call spir_func i32 @_Z21__spirv_FSigmoidINTELi(i32 %a)
  ret void
}

define spir_func void @test_bool(i1 %a) {
  %1 = call spir_func i1 @_Z21__spirv_FSigmoidINTELb(i1 %a)
  ret void
}

define spir_func void @test_mismatch_component(half %a) {
  %1 = call spir_func float @_Z21__spirv_FSigmoidINTELDh(half %a)
  ret void
}

define spir_func void @test_mismatch_count(<8 x float> %a) {
  %1 = call spir_func <4 x float> @_Z21__spirv_FSigmoidINTELDv8_f(<8 x float> %a)
  ret void
}

declare spir_func double @_Z21__spirv_FSigmoidINTELd(double)
declare spir_func <2 x double> @_Z21__spirv_FSigmoidINTELDv2_d(<2 x double>)
declare spir_func bfloat @_Z21__spirv_FSigmoidINTELDF16b(bfloat)
declare spir_func i32 @_Z21__spirv_FSigmoidINTELi(i32)
declare spir_func i1 @_Z21__spirv_FSigmoidINTELb(i1)
declare spir_func float @_Z21__spirv_FSigmoidINTELDh(half)
declare spir_func <4 x float> @_Z21__spirv_FSigmoidINTELDv8_f(<8 x float>)
