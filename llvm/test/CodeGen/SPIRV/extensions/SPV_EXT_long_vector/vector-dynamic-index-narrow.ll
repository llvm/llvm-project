; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector %s -o - | FileCheck %s --check-prefixes=CHECK,NOFREEZE
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_KHR_poison_freeze %s -o - | FileCheck %s --check-prefixes=CHECK,FREEZE
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_KHR_poison_freeze %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG:    %[[#I8:]] = OpTypeInt 8 0

; CHECK-LABEL:  Begin function extract
; CHECK-NEXT:   %[[#V:]] = OpFunctionParameter
; CHECK-NEXT:   %[[#Idx:]] = OpFunctionParameter %[[#I8]]
; CHECK:        OpLabel
; NOFREEZE-NEXT: %[[#]] = OpVectorExtractDynamic %[[#]] %[[#V]] %[[#Idx]]
; FREEZE-NEXT:  %[[#Fr:]] = OpFreezeKHR %[[#I8]] %[[#Idx]]
; FREEZE-NEXT:  %[[#]] = OpVectorExtractDynamic %[[#]] %[[#V]] %[[#Fr]]
define i32 @extract(<300 x i32> %v, i8 %i) {
  %e = extractelement <300 x i32> %v, i8 %i
  ret i32 %e
}
