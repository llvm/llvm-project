; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls,+SPV_INTEL_float_controls2 %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls,+SPV_INTEL_float_controls2 %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: OpExecutionMode %[[#RTZ:]] RoundingModeRTZ 32
; CHECK-DAG: OpExecutionMode %[[#RTZ64:]] RoundingModeRTZ 64
; CHECK-DAG: OpExecutionMode %[[#RTP:]] RoundingModeRTPINTEL 32
; CHECK-DAG: OpExecutionMode %[[#RTN:]] RoundingModeRTNINTEL 32
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Zero:]] = OpConstantNull %[[#I32]]
; CHECK-DAG: %[[#One:]] = OpConstant %[[#I32]] 1
; CHECK-DAG: %[[#Two:]] = OpConstant %[[#I32]] 2
; CHECK-DAG: %[[#Three:]] = OpConstant %[[#I32]] 3

; CHECK: OpFunction
; CHECK: OpReturnValue %[[#One]]
define spir_func i32 @helper() {
  %r = call i32 @llvm.get.rounding()
  ret i32 %r
}

; CHECK: OpFunction
; CHECK: %[[#Out:]] = OpFunctionParameter
; CHECK: OpStore %[[#Out]] %[[#One]]
define spir_kernel void @kernel_default(ptr addrspace(1) %out) {
  %r = call i32 @llvm.get.rounding()
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; CHECK: %[[#RTZ]] = OpFunction
; CHECK: %[[#Out:]] = OpFunctionParameter
; CHECK: OpStore %[[#Out]] %[[#Zero]]
define spir_kernel void @kernel_rtz(ptr addrspace(1) %out) {
  %r = call i32 @llvm.get.rounding()
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; CHECK: %[[#RTZ64]] = OpFunction
; CHECK: %[[#Out:]] = OpFunctionParameter
; CHECK: OpStore %[[#Out]] %[[#One]]
define spir_kernel void @kernel_rtz64(ptr addrspace(1) %out) {
  %r = call i32 @llvm.get.rounding()
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; CHECK: %[[#RTP]] = OpFunction
; CHECK: %[[#Out:]] = OpFunctionParameter
; CHECK: OpStore %[[#Out]] %[[#Two]]
define spir_kernel void @kernel_rtp(ptr addrspace(1) %out) {
  %r = call i32 @llvm.get.rounding()
  store i32 %r, ptr addrspace(1) %out
  ret void
}

; CHECK: %[[#RTN]] = OpFunction
; CHECK: %[[#Out:]] = OpFunctionParameter
; CHECK: OpStore %[[#Out]] %[[#Three]]
define spir_kernel void @kernel_rtn(ptr addrspace(1) %out) {
  %r = call i32 @llvm.get.rounding()
  store i32 %r, ptr addrspace(1) %out
  ret void
}

!spirv.ExecutionMode = !{!0, !1, !2, !3}
!0 = !{ptr @kernel_rtz, i32 4463, i32 32}
!1 = !{ptr @kernel_rtz64, i32 4463, i32 64}
!2 = !{ptr @kernel_rtp, i32 5620, i32 32}
!3 = !{ptr @kernel_rtn, i32 5621, i32 32}
