; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-fp-contract=on %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-fp-contract=fast %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-fp-contract=off %s -o - | FileCheck %s --check-prefix=CHECK-OFF
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls2 --spirv-fp-contract=off %s -o - | FileCheck %s --check-prefix=CHECK-FC2-OFF
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls2 --spirv-fp-contract=off %s -o - -filetype=obj | spirv-val %}

; CHECK-DEFAULT: OpEntryPoint Kernel %[[#ENTRY:]] "foo"
; CHECK-DEFAULT-NOT: OpExecutionMode %[[#ENTRY]] ContractionOff

; CHECK-OFF: OpEntryPoint Kernel %[[#ENTRY:]] "foo"
; CHECK-OFF: OpExecutionMode %[[#ENTRY]] ContractionOff

; CHECK-FC2-OFF-DAG: OpCapability FloatControls2
; CHECK-FC2-OFF-DAG: OpExtension "SPV_KHR_float_controls2"
; CHECK-FC2-OFF: OpEntryPoint Kernel %[[#ENTRY:]] "foo"
; CHECK-FC2-OFF: OpExecutionModeId %[[#ENTRY]] FPFastMathDefault %[[#FLOAT:]] %[[#]]
; CHECK-FC2-OFF: %[[#FLOAT]] = OpTypeFloat 32
define spir_kernel void @foo(float %f) {
entry:
  ret void
}

!opencl.enable.FP_CONTRACT = !{}
