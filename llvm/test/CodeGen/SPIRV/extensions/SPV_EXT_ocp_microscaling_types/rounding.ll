; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %s -o - | FileCheck %s --implicit-check-not=SaturatedToLargestFloat8NormalConversionEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %s -o - -filetype=obj | spirv-val %}

; Saturation is not decorated for E2M1, rounding modes other than RTE are.

; CHECK: OpDecorate %[[#C:]] FPRoundingMode RTZ
; CHECK: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK: %[[#E2M1V2:]] = OpTypeVector %[[#E2M1]] 2
; CHECK: %[[#C]] = OpFConvert %[[#E2M1V2]]
define spir_func i8 @f(<2 x half> %x) {
  %v = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.towardzero", i1 true)
  %r = bitcast <2 x i4> %v to i8
  ret i8 %r
}
