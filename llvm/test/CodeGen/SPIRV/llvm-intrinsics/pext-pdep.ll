; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#V4I32:]] = OpTypeVector %[[#I32]] 4
; CHECK-DAG: %[[#Bool:]] = OpTypeBool
; CHECK-DAG: %[[#One:]] = OpConstant %[[#I32]] 1{{$}}
; CHECK-DAG: %[[#Sixteen:]] = OpConstant %[[#I32]] 16{{$}}
; CHECK-DAG: %[[#AllOnes:]] = OpConstant %[[#I32]] 4294967295{{$}}
; CHECK-DAG: %[[#VOne:]] = OpConstantComposite %[[#V4I32]] %[[#One]] %[[#One]] %[[#One]] %[[#One]]
; CHECK-DAG: %[[#VSixteen:]] = OpConstantComposite %[[#V4I32]] %[[#Sixteen]] %[[#Sixteen]] %[[#Sixteen]] %[[#Sixteen]]
; CHECK-DAG: %[[#VAllOnes:]] = OpConstantComposite %[[#V4I32]] %[[#AllOnes]] %[[#AllOnes]] %[[#AllOnes]] %[[#AllOnes]]

; CHECK: OpFunction %[[#I32]] None
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#I32]]
; CHECK: OpBitwiseAnd %[[#I32]] %[[#A]] %[[#M]]
; CHECK-NEXT: %[[#NotM:]] = OpBitwiseXor %[[#I32]] %[[#M]] %[[#AllOnes]]
; CHECK-NEXT: OpShiftLeftLogical %[[#I32]] %[[#NotM]] %[[#One]]
; CHECK: %[[#Sh:]] = OpShiftRightLogical %[[#I32]] %[[#]] %[[#Sixteen]]
; CHECK-NEXT: %[[#Xor:]] = OpBitwiseXor %[[#I32]] %[[#]] %[[#]]
; CHECK-NEXT: %[[#R:]] = OpBitwiseOr %[[#I32]] %[[#Xor]] %[[#Sh]]
; CHECK-NEXT: OpReturnValue %[[#R]]
define spir_func i32 @pext_i32(i32 %a, i32 %m) {
  %r = call i32 @llvm.pext.i32(i32 %a, i32 %m)
  ret i32 %r
}

; CHECK: OpFunction %[[#I32]] None
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#I32]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#I32]]
; CHECK: %[[#NotM:]] = OpBitwiseXor %[[#I32]] %[[#M]] %[[#AllOnes]]
; CHECK-NEXT: OpShiftLeftLogical %[[#I32]] %[[#NotM]] %[[#One]]
; CHECK: OpShiftLeftLogical %[[#I32]] %[[#A]] %[[#Sixteen]]
; CHECK: %[[#Sh:]] = OpShiftLeftLogical %[[#I32]] %[[#]] %[[#One]]
; CHECK: %[[#Hi:]] = OpBitwiseAnd %[[#I32]] %[[#Sh]] %[[#]]
; CHECK-NEXT: %[[#X:]] = OpBitwiseOr %[[#I32]] %[[#]] %[[#Hi]]
; CHECK-NEXT: %[[#R:]] = OpBitwiseAnd %[[#I32]] %[[#X]] %[[#M]]
; CHECK-NEXT: OpReturnValue %[[#R]]
define spir_func i32 @pdep_i32(i32 %a, i32 %m) {
  %r = call i32 @llvm.pdep.i32(i32 %a, i32 %m)
  ret i32 %r
}

; CHECK: OpFunction %[[#V4I32]] None
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#V4I32]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#V4I32]]
; CHECK: OpBitwiseAnd %[[#V4I32]] %[[#A]] %[[#M]]
; CHECK-NEXT: %[[#NotM:]] = OpBitwiseXor %[[#V4I32]] %[[#M]] %[[#VAllOnes]]
; CHECK-NEXT: OpShiftLeftLogical %[[#V4I32]] %[[#NotM]] %[[#VOne]]
; CHECK: %[[#Sh:]] = OpShiftRightLogical %[[#V4I32]] %[[#]] %[[#VSixteen]]
; CHECK-NEXT: %[[#Xor:]] = OpBitwiseXor %[[#V4I32]] %[[#]] %[[#]]
; CHECK-NEXT: %[[#R:]] = OpBitwiseOr %[[#V4I32]] %[[#Xor]] %[[#Sh]]
; CHECK-NEXT: OpReturnValue %[[#R]]
define spir_func <4 x i32> @pext_v4i32(<4 x i32> %a, <4 x i32> %m) {
  %r = call <4 x i32> @llvm.pext.v4i32(<4 x i32> %a, <4 x i32> %m)
  ret <4 x i32> %r
}

; CHECK: OpFunction %[[#V4I32]] None
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#V4I32]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#V4I32]]
; CHECK: %[[#NotM:]] = OpBitwiseXor %[[#V4I32]] %[[#M]] %[[#VAllOnes]]
; CHECK-NEXT: OpShiftLeftLogical %[[#V4I32]] %[[#NotM]] %[[#VOne]]
; CHECK: OpShiftLeftLogical %[[#V4I32]] %[[#A]] %[[#VSixteen]]
; CHECK: %[[#Sh:]] = OpShiftLeftLogical %[[#V4I32]] %[[#]] %[[#VOne]]
; CHECK: %[[#Hi:]] = OpBitwiseAnd %[[#V4I32]] %[[#Sh]] %[[#]]
; CHECK-NEXT: %[[#X:]] = OpBitwiseOr %[[#V4I32]] %[[#]] %[[#Hi]]
; CHECK-NEXT: %[[#R:]] = OpBitwiseAnd %[[#V4I32]] %[[#X]] %[[#M]]
; CHECK-NEXT: OpReturnValue %[[#R]]
define spir_func <4 x i32> @pdep_v4i32(<4 x i32> %a, <4 x i32> %m) {
  %r = call <4 x i32> @llvm.pdep.v4i32(<4 x i32> %a, <4 x i32> %m)
  ret <4 x i32> %r
}

; CHECK: OpFunction %[[#Bool]] None
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#Bool]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#Bool]]
; CHECK-NEXT: OpLabel
; CHECK-NEXT: %[[#R:]] = OpLogicalAnd %[[#Bool]] %[[#A]] %[[#M]]
; CHECK-NEXT: OpReturnValue %[[#R]]
define spir_func i1 @pext_i1(i1 %a, i1 %m) {
  %r = call i1 @llvm.pext.i1(i1 %a, i1 %m)
  ret i1 %r
}

; CHECK: OpFunction %[[#Bool]] None
; CHECK-NEXT: %[[#A:]] = OpFunctionParameter %[[#Bool]]
; CHECK-NEXT: %[[#M:]] = OpFunctionParameter %[[#Bool]]
; CHECK-NEXT: OpLabel
; CHECK-NEXT: %[[#R:]] = OpLogicalAnd %[[#Bool]] %[[#A]] %[[#M]]
; CHECK-NEXT: OpReturnValue %[[#R]]
define spir_func i1 @pdep_i1(i1 %a, i1 %m) {
  %r = call i1 @llvm.pdep.i1(i1 %a, i1 %m)
  ret i1 %r
}
