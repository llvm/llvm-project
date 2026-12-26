; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls,+SPV_INTEL_float_controls2,+SPV_INTEL_function_pointers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls,+SPV_INTEL_float_controls2,+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: OpExecutionMode %[[#RTZ:]] RoundingModeRTZ 32
; CHECK-DAG: OpExecutionMode %[[#RTZ64:]] RoundingModeRTZ 64
; CHECK-DAG: OpExecutionMode %[[#RTP:]] RoundingModeRTPINTEL 32
; CHECK-DAG: OpExecutionMode %[[#RTN:]] RoundingModeRTNINTEL 32
; CHECK-DAG: OpName %[[#NotCalled:]] "not_called"
; CHECK-DAG: OpName %[[#RTZLeaf:]] "rtz_leaf"
; CHECK-DAG: OpName %[[#Mixed:]] "mixed"
; CHECK-DAG: OpName %[[#Indirect:]] "indirect"
; CHECK-DAG: OpName %[[#Passed:]] "passed"
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Zero:]] = OpConstantNull %[[#I32]]
; CHECK-DAG: %[[#One:]] = OpConstant %[[#I32]] 1
; CHECK-DAG: %[[#Two:]] = OpConstant %[[#I32]] 2
; CHECK-DAG: %[[#Three:]] = OpConstant %[[#I32]] 3
; CHECK-DAG: %[[#MinusOne:]] = OpConstant %[[#I32]] 4294967295

declare spir_func void @sink(ptr addrspace(9))

; CHECK: %[[#NotCalled]] = OpFunction
; CHECK: OpReturnValue %[[#One]]
define spir_func i32 @not_called() {
  %r = call i32 @llvm.get.rounding()
  ret i32 %r
}

; CHECK: %[[#RTZLeaf]] = OpFunction
; CHECK: OpReturnValue %[[#Zero]]
define spir_func i32 @rtz_leaf() {
  %r = call i32 @llvm.get.rounding()
  ret i32 %r
}

define spir_func i32 @rtz_mid() {
  %r = call i32 @rtz_leaf()
  ret i32 %r
}

; CHECK: %[[#Mixed]] = OpFunction
; CHECK: OpReturnValue %[[#MinusOne]]
define spir_func i32 @mixed() {
  %r = call i32 @llvm.get.rounding()
  ret i32 %r
}

; CHECK: %[[#Indirect]] = OpFunction
; CHECK: OpReturnValue %[[#MinusOne]]
define spir_func i32 @indirect() {
  %r = call i32 @llvm.get.rounding()
  ret i32 %r
}

; CHECK: %[[#Passed]] = OpFunction
; CHECK: OpReturnValue %[[#MinusOne]]
define spir_func i32 @passed() addrspace(9) {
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
  %a = call i32 @rtz_mid()
  %b = call i32 @mixed()
  store ptr @indirect, ptr addrspace(1) %out
  call void @sink(ptr addrspace(9) @passed)
  ret void
}

; A second entry point reaching rtz_leaf with the same mode.
define spir_kernel void @kernel_rtz_too() {
  %a = call i32 @rtz_leaf()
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
  %b = call i32 @mixed()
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

!spirv.ExecutionMode = !{!0, !1, !2, !3, !4}
!0 = !{ptr @kernel_rtz, i32 4463, i32 32}
!1 = !{ptr @kernel_rtz64, i32 4463, i32 64}
!2 = !{ptr @kernel_rtp, i32 5620, i32 32}
!3 = !{ptr @kernel_rtn, i32 5621, i32 32}
!4 = !{ptr @kernel_rtz_too, i32 4463, i32 32}
