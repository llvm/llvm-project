; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %s -o - | FileCheck %s --implicit-check-not=SaturatedToLargestFloat8NormalConversionEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types %s -o - -filetype=obj | spirv-val %}

; Saturation is not decorated for E2M1, rounding modes other than RTE are.

; CHECK: OpDecorate %[[#RTZ:]] FPRoundingMode RTZ
; CHECK-NEXT: OpDecorate %[[#RTP:]] FPRoundingMode RTP
; CHECK-NEXT: OpDecorate %[[#RTN:]] FPRoundingMode RTN
; CHECK-NOT: FPRoundingMode
; CHECK: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK: %[[#E2M1V2:]] = OpTypeVector %[[#E2M1]] 2

; CHECK: %[[#RTE:]] = OpFConvert %[[#E2M1V2]]
; CHECK: %[[#RTZ]] = OpFConvert %[[#E2M1V2]]
; CHECK: %[[#RTP]] = OpFConvert %[[#E2M1V2]]
; CHECK: %[[#RTN]] = OpFConvert %[[#E2M1V2]]
define spir_func void @f(<2 x half> %x, ptr addrspace(1) %p) {
  %rte = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %rte.i = bitcast <2 x i4> %rte to i8
  store volatile i8 %rte.i, ptr addrspace(1) %p
  %rtz = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.towardzero", i1 true)
  %rtz.i = bitcast <2 x i4> %rtz to i8
  store volatile i8 %rtz.i, ptr addrspace(1) %p
  %rtp = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.upward", i1 false)
  %rtp.i = bitcast <2 x i4> %rtp to i8
  store volatile i8 %rtp.i, ptr addrspace(1) %p
  %rtn = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.downward", i1 false)
  %rtn.i = bitcast <2 x i4> %rtn to i8
  store volatile i8 %rtn.i, ptr addrspace(1) %p
  ret void
}
