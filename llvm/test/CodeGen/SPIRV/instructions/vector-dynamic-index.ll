; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefixes=CHECK,CL
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o - | FileCheck %s --check-prefixes=CHECK,VK
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %s -o - | FileCheck %s --check-prefixes=CHECK,FREEZE
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %s -o - -filetype=obj | spirv-val %}

; CL-DAG:     %[[#Ext:]] = OpExtInstImport "OpenCL.std"
; FREEZE-DAG: %[[#Ext:]] = OpExtInstImport "OpenCL.std"
; VK-DAG:     %[[#Ext:]] = OpExtInstImport "GLSL.std.450"
; CHECK-DAG:  %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG:  %[[#I64:]] = OpTypeInt 64 0
; CHECK-DAG:  %[[#F32:]] = OpTypeFloat 32
; CHECK-DAG:  %[[#Three:]] = OpConstant %[[#I32]] 3
; CHECK-DAG:  %[[#Two:]] = OpConstant %[[#I64]] 2

; CHECK-LABEL: Begin function extract
; CHECK-NEXT: %[[#V:]] = OpFunctionParameter
; CHECK-NEXT: %[[#Idx:]] = OpFunctionParameter %[[#I32]]
; CHECK:      OpLabel
; CL-NEXT:    %[[#C:]] = OpExtInst %[[#I32]] %[[#Ext]] u_min %[[#Idx]] %[[#Three]]
; VK-NEXT:    %[[#C:]] = OpExtInst %[[#I32]] %[[#Ext]] UMin %[[#Idx]] %[[#Three]]
; FREEZE-NEXT: %[[#Fr:]] = OpFreezeKHR %[[#I32]] %[[#Idx]]
; FREEZE-NEXT: %[[#C:]] = OpExtInst %[[#I32]] %[[#Ext]] u_min %[[#Fr]] %[[#Three]]
; CHECK-NEXT: %[[#]] = OpVectorExtractDynamic %[[#F32]] %[[#V]] %[[#C]]
define float @extract(<4 x float> %v, i32 %i) {
  %e = extractelement <4 x float> %v, i32 %i
  ret float %e
}

; CHECK-LABEL: Begin function insert
; CHECK-NEXT: %[[#V:]] = OpFunctionParameter
; CHECK-NEXT: %[[#X:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#Idx:]] = OpFunctionParameter %[[#I64]]
; CHECK:      OpLabel
; CL-NEXT:    %[[#C:]] = OpExtInst %[[#I64]] %[[#Ext]] u_min %[[#Idx]] %[[#Two]]
; VK-NEXT:    %[[#C:]] = OpExtInst %[[#I64]] %[[#Ext]] UMin %[[#Idx]] %[[#Two]]
; FREEZE-NEXT: %[[#Fr:]] = OpFreezeKHR %[[#I64]] %[[#Idx]]
; FREEZE-NEXT: %[[#C:]] = OpExtInst %[[#I64]] %[[#Ext]] u_min %[[#Fr]] %[[#Two]]
; CHECK-NEXT: %[[#]] = OpVectorInsertDynamic %[[#]] %[[#V]] %[[#X]] %[[#C]]
define <3 x i32> @insert(<3 x i32> %v, i32 %x, i64 %i) {
  %r = insertelement <3 x i32> %v, i32 %x, i64 %i
  ret <3 x i32> %r
}
