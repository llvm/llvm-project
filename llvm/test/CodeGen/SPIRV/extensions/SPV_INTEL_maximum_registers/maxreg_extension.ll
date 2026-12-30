; RUN: split-file %s %t
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_maximum_registers %t/modes.ll -o - | FileCheck %t/modes.ll
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_maximum_registers %t/modes.ll -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %t/modes.ll -o - | FileCheck %t/modes.ll --check-prefix=CHECK-NO-EXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %t/modes.ll -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_maximum_registers %t/reuse.ll -o - | FileCheck %t/reuse.ll
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_maximum_registers %t/reuse.ll -o - -filetype=obj | spirv-val %}

;--- modes.ll
; CHECK: OpCapability RegisterLimitsINTEL
; CHECK: OpExtension "SPV_INTEL_maximum_registers"
; CHECK: OpEntryPoint Kernel %[[#FUNC0:]] "main_l3"
; CHECK: OpEntryPoint Kernel %[[#FUNC1:]] "main_l6"
; CHECK: OpEntryPoint Kernel %[[#FUNC2:]] "main_l9"
; CHECK: OpEntryPoint Kernel %[[#FUNC3:]] "main_l13"
; CHECK: OpEntryPoint Kernel %[[#FUNC4:]] "main_l19"

; CHECK: OpExecutionMode %[[#FUNC0]] MaximumRegistersINTEL 256
; CHECK: OpExecutionMode %[[#FUNC1]] MaximumRegistersINTEL 128
; CHECK: OpExecutionMode %[[#FUNC2]] NamedMaximumRegistersINTEL 0
; CHECK: OpExecutionModeId %[[#FUNC3]] MaximumRegistersIdINTEL %[[#CONST512:]]
; CHECK-NOT: MaximumRegisters

; The module has no i32 type, so one is emitted for the constant.
; CHECK: %[[#INT32:]] = OpTypeInt 32 0
; CHECK: %[[#CONST512]] = OpConstant %[[#INT32]] 512

; CHECK-NO-EXT-NOT: RegisterLimitsINTEL
; CHECK-NO-EXT-NOT: SPV_INTEL_maximum_registers
; CHECK-NO-EXT-NOT: MaximumRegisters
; CHECK-NO-EXT-NOT: OpConstant {{.*}} 512

define spir_kernel void @main_l3() !MaximumRegisters !0 {
  ret void
}

define spir_kernel void @main_l6() !MaximumRegisters !1 {
  ret void
}

define spir_kernel void @main_l9() !MaximumRegisters !2 {
  ret void
}

define spir_kernel void @main_l13() !MaximumRegisters !3 {
  ret void
}

define spir_kernel void @main_l19() {
  ret void
}

!0 = !{i32 256}
!1 = !{i32 128}
!2 = !{!"AutoINTEL"}
!3 = !{!4}
!4 = !{i32 512}

;--- reuse.ll
; The MaximumRegistersIdINTEL operand reuses an existing OpConstant with the
; same value, and a new constant is emitted only once.

; CHECK: OpEntryPoint Kernel %[[#K_STORE:]] "k_store"
; CHECK: OpEntryPoint Kernel %[[#K_SAME:]] "k_same"
; CHECK: OpEntryPoint Kernel %[[#K_NEW0:]] "k_new0"
; CHECK: OpEntryPoint Kernel %[[#K_NEW1:]] "k_new1"

; CHECK: OpExecutionModeId %[[#K_STORE]] MaximumRegistersIdINTEL %[[#C512:]]
; CHECK: OpExecutionModeId %[[#K_SAME]] MaximumRegistersIdINTEL %[[#C512]]
; CHECK: OpExecutionModeId %[[#K_NEW0]] MaximumRegistersIdINTEL %[[#C64:]]
; CHECK: OpExecutionModeId %[[#K_NEW1]] MaximumRegistersIdINTEL %[[#C64]]

; CHECK: %[[#INT32:]] = OpTypeInt 32 0
; CHECK: %[[#C512]] = OpConstant %[[#INT32]] 512
; CHECK-NOT: OpTypeInt 32 0
; CHECK-NOT: OpConstant %[[#INT32]] 512
; CHECK: %[[#C64]] = OpConstant %[[#INT32]] 64
; CHECK-NOT: OpConstant %[[#INT32]] {{512|64}}
; CHECK: OpFunction

define spir_kernel void @k_store(ptr addrspace(1) %p) !MaximumRegisters !0 {
  store i32 512, ptr addrspace(1) %p
  ret void
}

define spir_kernel void @k_same() !MaximumRegisters !0 {
  ret void
}

define spir_kernel void @k_new0() !MaximumRegisters !2 {
  ret void
}

define spir_kernel void @k_new1() !MaximumRegisters !2 {
  ret void
}

!0 = !{!1}
!1 = !{i32 512}
!2 = !{!3}
!3 = !{i32 64}
