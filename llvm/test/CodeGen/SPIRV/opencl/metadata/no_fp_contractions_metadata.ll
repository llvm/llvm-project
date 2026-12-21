; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-fp-contract=on %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-fp-contract=off %s -o - | FileCheck %s --check-prefix=CHECK-DEFAULT
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-fp-contract=fast %s -o - | FileCheck %s --check-prefix=CHECK-FAST
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls2 %s -o - | FileCheck %s --check-prefix=CHECK-FC2
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_float_controls2 %s -o - -filetype=obj | spirv-val %}

; CHECK-DEFAULT: OpEntryPoint Kernel %[[#ENTRY:]] "foo"
; CHECK-DEFAULT: OpExecutionMode %[[#ENTRY]] ContractionOff

; CHECK-FAST: OpEntryPoint Kernel %[[#ENTRY:]] "foo"
; CHECK-FAST-NOT: OpExecutionMode %[[#ENTRY]] ContractionOff

; CHECK-FC2-DAG: OpCapability FloatControls2
; CHECK-FC2-DAG: OpExtension "SPV_KHR_float_controls2"
; CHECK-FC2: OpEntryPoint Kernel %[[#ENTRY:]] "foo"
; CHECK-FC2: OpExecutionModeId %[[#ENTRY]] FPFastMathDefault %[[#FLOAT:]] %[[#]]
; CHECK-FC2: %[[#FLOAT]] = OpTypeFloat 32
define spir_kernel void @foo(float %f) {
entry:
  ret void
}
