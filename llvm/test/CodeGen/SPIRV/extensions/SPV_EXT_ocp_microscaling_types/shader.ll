; RUN: split-file %s %t
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/from.ll -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/from.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}
; RUN: not llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_ocp_microscaling_types %t/to.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-TO

; The Vulkan environment allows OpFConvert to consume E2M1, but not to
; produce it.

; CHECK: OpCapability Float4EXT
; CHECK: OpExtension "SPV_EXT_ocp_microscaling_types"
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK-DAG: %[[#E2M1V4:]] = OpTypeVector %[[#E2M1]] 4
; CHECK: %[[#B:]] = OpBitcast %[[#E2M1V4]]
; CHECK: OpFConvert %[[#]] %[[#B]]

; CHECK-TO: error: {{.*}} conversions to 4-bit floating-point types are not supported in shaders

;--- from.ll
@in = external addrspace(10) global i16
@out = external addrspace(10) global <4 x half>

define void @main() #0 {
  %x = load i16, ptr addrspace(10) @in
  %v = bitcast i16 %x to <4 x i4>
  %r = call <4 x half> @llvm.convert.from.arbitrary.fp.v4f16.v4i4(<4 x i4> %v, metadata !"Float4E2M1FN")
  store <4 x half> %r, ptr addrspace(10) @out
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- to.ll
@in = external addrspace(10) global <4 x half>
@out = external addrspace(10) global i16

define void @main() #0 {
  %x = load <4 x half>, ptr addrspace(10) @in
  %v = call <4 x i4> @llvm.convert.to.arbitrary.fp.v4i4.v4f16(<4 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %r = bitcast <4 x i4> %v to i16
  store i16 %r, ptr addrspace(10) @out
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
