; RUN: split-file %s %t
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_float8 %t/rte.ll -o - | FileCheck %s --implicit-check-not=FPRoundingMode
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_float8 %t/rte.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}
; RUN: not llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_float8 %t/rtz.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-RTZ

; CHECK-DAG: OpCapability Float8EXT
; CHECK-DAG: OpExtension "SPV_EXT_float8"
; CHECK-DAG: %[[#E4M3:]] = OpTypeFloat 8 4214
; CHECK: OpFConvert %[[#E4M3]]

; CHECK-RTZ: error: {{.*}} rounding modes other than round to nearest even are not supported for 8-bit floating-point conversions in shaders

;--- rte.ll
@in = external addrspace(10) global half
@out = external addrspace(10) global i8

define void @main() #0 {
  %x = load half, ptr addrspace(10) @in
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  store i8 %r, ptr addrspace(10) @out
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- rtz.ll
@in = external addrspace(10) global half
@out = external addrspace(10) global i8

define void @main() #0 {
  %x = load half, ptr addrspace(10) @in
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.towardzero", i1 false)
  store i8 %r, ptr addrspace(10) @out
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
