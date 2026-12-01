; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv-unknown-vulkan %s -o - | FileCheck %s --implicit-check-not=UniformConstant
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan %s -o - -filetype=obj | spirv-val %}

; Shader memsets copy from an initialized Private variable.
; CHECK-DAG: %[[#Int8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#Const4:]] = OpConstant %[[#]] 4
; CHECK-DAG: %[[#Arr:]] = OpTypeArray %[[#Int8]] %[[#Const4]]
; CHECK-DAG: %[[#PrivPtr:]] = OpTypePointer Private %[[#Arr]]
; CHECK-DAG: %[[#Const21:]] = OpConstant %[[#Int8]] 21
; CHECK-DAG: %[[#Init:]] = OpConstantComposite %[[#Arr]] %[[#Const21]] %[[#Const21]] %[[#Const21]] %[[#Const21]]
; CHECK-DAG: %[[#Src:]] = OpVariable %[[#PrivPtr]] Private %[[#Init]]
; CHECK: %[[#Dst:]] = OpVariable %[[#]] Function
; CHECK: OpCopyMemory %[[#Dst]] %[[#Src]]{{$}}

define void @main() #0 {
entry:
  %x = alloca [4 x i8]
  call void @llvm.memset.p0.i32(ptr align 4 %x, i8 21, i32 4, i1 false)
  ret void
}

declare void @llvm.memset.p0.i32(ptr, i8, i32, i1 immarg)

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
