; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_INTEL_masked_gather_scatter %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_INTEL_masked_gather_scatter %s -o - -filetype=obj | spirv-val %}

; The pointer vector is the only long vector in the module.

; CHECK-DAG: OpCapability LongVectorEXT
; CHECK-DAG: OpExtension "SPV_EXT_long_vector"
; CHECK-DAG: %[[#INT8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#PTR:]] = OpTypePointer CrossWorkgroup %[[#INT8]]
; CHECK-DAG: %[[#VEC:]] = OpTypeVector %[[#PTR]] 17
; CHECK-NOT: OpTypeVectorIdEXT
; CHECK: OpFunction %[[#VEC]]
; CHECK: %[[#PARAM:]] = OpFunctionParameter %[[#VEC]]
; CHECK: OpReturnValue %[[#PARAM]]

define spir_func <17 x ptr addrspace(1)> @f(<17 x ptr addrspace(1)> %v) {
  ret <17 x ptr addrspace(1)> %v
}
