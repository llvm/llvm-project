; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o - | FileCheck %s --check-prefix=SHADER

; An out-of-range fptosi/fptoui (and lrint/lround) is poison or a
; non-deterministic value, but an out-of-range OpConvertFToS/OpConvertFToU is
; undefined behavior. On Kernel targets the conversion is decorated with
; SaturatedConversion, which defines the result for every input.
; SaturatedConversion needs the Kernel capability, so Shader targets don't get it.

; CHECK: OpDecorate %[[#FPTOSI:]] SaturatedConversion
; CHECK: OpDecorate %[[#FPTOUI:]] SaturatedConversion
; CHECK: OpDecorate %[[#VEC:]] SaturatedConversion
; CHECK: OpDecorate %[[#LRINT:]] SaturatedConversion
; CHECK: OpDecorate %[[#LROUND:]] SaturatedConversion
; CHECK-NOT: SaturatedConversion

; SHADER-NOT: SaturatedConversion

; CHECK: %[[#FPTOSI]] = OpConvertFToS
define spir_func i32 @fptosi(float %x) {
  %r = fptosi float %x to i32
  ret i32 %r
}

; CHECK: %[[#FPTOUI]] = OpConvertFToU
define spir_func i32 @fptoui(float %x) {
  %r = fptoui float %x to i32
  ret i32 %r
}

; CHECK: %[[#VEC]] = OpConvertFToS
define spir_func <4 x i32> @fptosi_vec(<4 x float> %x) {
  %r = fptosi <4 x float> %x to <4 x i32>
  ret <4 x i32> %r
}

; CHECK: %[[#LRINT]] = OpConvertFToS
define spir_func i32 @lrint(float %x) {
  %r = call i32 @llvm.lrint.i32.f32(float %x)
  ret i32 %r
}

; CHECK: %[[#LROUND]] = OpConvertFToS
define spir_func i32 @lround(float %x) {
  %r = call i32 @llvm.lround.i32.f32(float %x)
  ret i32 %r
}
