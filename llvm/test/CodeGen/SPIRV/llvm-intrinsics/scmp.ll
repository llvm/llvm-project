; RUN: llc -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; RUN: llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_long_vector %s -o - | FileCheck %s --check-prefix=LONGVEC
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute --spirv-ext=+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#TypeI8:]] = OpTypeInt 8 0 
; CHECK-DAG: %[[#TypeI16:]] = OpTypeInt 16 0 
; CHECK-DAG: %[[#TypeI32:]] = OpTypeInt 32 0 
; CHECK-DAG: %[[#TypeI64:]] = OpTypeInt 64 0 

; CHECK-DAG: %[[#CmpI64ConstMinusOne:]] = OpConstant %[[#TypeI64]] 18446744073709551615

; CHECK-DAG: %[[#CmpI8ConstOne:]] = OpConstant %[[#TypeI8]] 1 
; CHECK-DAG: %[[#CmpI8ConstZero:]] = OpConstantNull %[[#TypeI8]]
; CHECK-DAG: %[[#CmpI8ConstMinusOne:]] = OpConstant %[[#TypeI8]] 255 

; CHECK-DAG: %[[#CmpI16ConstOne:]] = OpConstant %[[#TypeI16]] 1 
; CHECK-DAG: %[[#CmpI16ConstZero:]] = OpConstantNull %[[#TypeI16]]
; CHECK-DAG: %[[#CmpI16ConstMinusOne:]] = OpConstant %[[#TypeI16]] 65535 

; CHECK-DAG: %[[#CmpI32ConstOne:]] = OpConstant %[[#TypeI32]] 1 
; CHECK-DAG: %[[#CmpI32ConstZero:]] = OpConstantNull %[[#TypeI32]]
; CHECK-DAG: %[[#CmpI32ConstMinusOne:]] = OpConstant %[[#TypeI32]] 4294967295 

; CHECK-DAG: %[[#CmpI64ConstOne:]] = OpConstant %[[#TypeI64]] 1 
; CHECK-DAG: %[[#CmpI64ConstZero:]] = OpConstantNull %[[#TypeI64]]

; CHECK-DAG: %[[#TypeBool:]] = OpTypeBool
; CHECK-DAG: %[[#TypeVBool:]] = OpTypeVector %[[#TypeBool]] 4

; CHECK-DAG: %[[#TypeV4I8:]] = OpTypeVector %[[#TypeI8]] 4 
; CHECK-DAG: %[[#TypeV4I16:]] = OpTypeVector %[[#TypeI16]] 4 
; CHECK-DAG: %[[#TypeV4I32:]] = OpTypeVector %[[#TypeI32]] 4 
; CHECK-DAG: %[[#TypeV4I64:]] = OpTypeVector %[[#TypeI64]] 4 

; CHECK-DAG: %[[#V4I8ConstOne:]] = OpConstantComposite %[[#TypeV4I8]] %[[#CmpI8ConstOne]] %[[#CmpI8ConstOne]] %[[#CmpI8ConstOne]] %[[#CmpI8ConstOne]]
; CHECK-DAG: %[[#V4I8ConstZero:]] = OpConstantNull %[[#TypeV4I8]]
; CHECK-DAG: %[[#V4I8ConstMinusOne:]] = OpConstantComposite %[[#TypeV4I8]] %[[#CmpI8ConstMinusOne]] %[[#CmpI8ConstMinusOne]] %[[#CmpI8ConstMinusOne]] %[[#CmpI8ConstMinusOne]]

; CHECK-DAG: %[[#V4I16ConstOne:]] = OpConstantComposite %[[#TypeV4I16]] %[[#CmpI16ConstOne]] %[[#CmpI16ConstOne]] %[[#CmpI16ConstOne]] %[[#CmpI16ConstOne]]
; CHECK-DAG: %[[#V4I16ConstZero:]] = OpConstantNull %[[#TypeV4I16]]
; CHECK-DAG: %[[#V4I16ConstMinusOne:]] = OpConstantComposite %[[#TypeV4I16]] %[[#CmpI16ConstMinusOne]] %[[#CmpI16ConstMinusOne]] %[[#CmpI16ConstMinusOne]] %[[#CmpI16ConstMinusOne]]

; CHECK-DAG: %[[#V4I32ConstOne:]] = OpConstantComposite %[[#TypeV4I32]] %[[#CmpI32ConstOne]] %[[#CmpI32ConstOne]] %[[#CmpI32ConstOne]] %[[#CmpI32ConstOne]]
; CHECK-DAG: %[[#V4I32ConstZero:]] = OpConstantNull %[[#TypeV4I32]]
; CHECK-DAG: %[[#V4I32ConstMinusOne:]] = OpConstantComposite %[[#TypeV4I32]] %[[#CmpI32ConstMinusOne]] %[[#CmpI32ConstMinusOne]] %[[#CmpI32ConstMinusOne]] %[[#CmpI32ConstMinusOne]]

; CHECK-DAG: %[[#V4I64ConstOne:]] = OpConstantComposite %[[#TypeV4I64]] %[[#CmpI64ConstOne]] %[[#CmpI64ConstOne]] %[[#CmpI64ConstOne]] %[[#CmpI64ConstOne]]
; CHECK-DAG: %[[#V4I64ConstZero:]] = OpConstantNull %[[#TypeV4I64]]
; CHECK-DAG: %[[#V4I64ConstMinusOne:]] = OpConstantComposite %[[#TypeV4I64]] %[[#CmpI64ConstMinusOne]] %[[#CmpI64ConstMinusOne]] %[[#CmpI64ConstMinusOne]] %[[#CmpI64ConstMinusOne]]

; LONGVEC-DAG: %[[#LVTypeI32:]] = OpTypeInt 32 0
; LONGVEC-DAG: %[[#LVTypeBool:]] = OpTypeBool
; LONGVEC-DAG: %[[#LVEight:]] = OpConstant %[[#LVTypeI32]] 8
; LONGVEC-DAG: %[[#LVTypeV8I32:]] = OpTypeVectorIdEXT %[[#LVTypeI32]] %[[#LVEight]]
; LONGVEC-DAG: %[[#LVTypeV8Bool:]] = OpTypeVectorIdEXT %[[#LVTypeBool]] %[[#LVEight]]

; CHECK: OpFunction
; CHECK: %[[#CmpI8R1:]] = OpSGreaterThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#CmpI8R2:]] = OpSLessThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#SelI8R1:]] = OpSelect %[[#TypeI8]] %[[#CmpI8R1]] %[[#CmpI8ConstOne]] %[[#CmpI8ConstZero]]
; CHECK: %[[#SelI8R2:]] = OpSelect %[[#TypeI8]] %[[#CmpI8R2]] %[[#CmpI8ConstMinusOne]] %[[#SelI8R1]]
; CHECK: OpReturnValue %[[#SelI8R2]] 
define range(i8 -1, 2) i8 @test_i8(i8 noundef %0, i8 noundef %1) {
  %3 = tail call i8 @llvm.scmp.i8.i8(i8 %0, i8 %1)
  ret i8 %3
}

; CHECK: OpFunction
; CHECK: %[[#CmpI16R1:]] = OpSGreaterThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#CmpI16R2:]] = OpSLessThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#SelI16R1:]] = OpSelect %[[#TypeI16]] %[[#CmpI16R1]] %[[#CmpI16ConstOne]] %[[#CmpI16ConstZero]]
; CHECK: %[[#SelI16R2:]] = OpSelect %[[#TypeI16]] %[[#CmpI16R2]] %[[#CmpI16ConstMinusOne]] %[[#SelI16R1]]
; CHECK: OpReturnValue %[[#SelI16R2]] 
define range(i16 -1, 2) i16 @test_i16(i16 noundef %0, i16 noundef %1) {
  %3 = tail call i16 @llvm.scmp.i16.i16(i16 %0, i16 %1)
  ret i16 %3
}

; CHECK: OpFunction
; CHECK: %[[#CmpI32R1:]] = OpSGreaterThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#CmpI32R2:]] = OpSLessThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#SelI32R1:]] = OpSelect %[[#TypeI32]] %[[#CmpI32R1]] %[[#CmpI32ConstOne]] %[[#CmpI32ConstZero]]
; CHECK: %[[#SelI32R2:]] = OpSelect %[[#TypeI32]] %[[#CmpI32R2]] %[[#CmpI32ConstMinusOne]] %[[#SelI32R1]]
; CHECK: OpReturnValue %[[#SelI32R2]] 
define range(i32 -1, 2) i32 @test_i32(i32 noundef %0, i32 noundef %1) {
  %3 = tail call i32 @llvm.scmp.i32.i32(i32 %0, i32 %1)
  ret i32 %3
}

; CHECK: OpFunction
; CHECK: %[[#CmpI64R1:]] = OpSGreaterThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#CmpI64R2:]] = OpSLessThan %[[#TypeBool]] %[[#]] %[[#]]
; CHECK: %[[#SelI64R1:]] = OpSelect %[[#TypeI64]] %[[#CmpI64R1]] %[[#CmpI64ConstOne]] %[[#CmpI64ConstZero]]
; CHECK: %[[#SelI64R2:]] = OpSelect %[[#TypeI64]] %[[#CmpI64R2]] %[[#CmpI64ConstMinusOne]] %[[#SelI64R1]]
; CHECK: OpReturnValue %[[#SelI64R2]] 
define range(i64 -1, 2) i64 @test_i64(i64 noundef %0, i64 noundef %1) {
  %3 = tail call i64 @llvm.scmp.i64.i64(i64 %0, i64 %1)
  ret i64 %3
}

; CHECK: OpFunction
; CHECK: %[[#V4I8R1:]] = OpSGreaterThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#V4I8R2:]] = OpSLessThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#SelectV4I8R1:]] = OpSelect %[[#TypeV4I8]] %[[#V4I8R1]] %[[#V4I8ConstOne]] %[[#V4I8ConstZero]]
; CHECK: %[[#SelectV4I8R2:]] = OpSelect %[[#TypeV4I8]] %[[#V4I8R2]] %[[#V4I8ConstMinusOne]] %[[#SelectV4I8R1]]
; CHECK: OpReturnValue %[[#SelectV4I8R2]] 
define range(i8 -1, 2) <4 x i8> @test_v4i8(<4 x i8> noundef %0, <4 x i8> noundef %1) {
  %3 = tail call <4 x i8> @llvm.scmp.v4i8.v4i8(<4 x i8> %0, <4 x i8> %1)
  ret <4 x i8> %3
}

; CHECK: OpFunction
; CHECK: %[[#V4I16R1:]] = OpSGreaterThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#V4I16R2:]] = OpSLessThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#SelectV4I16R1:]] = OpSelect %[[#TypeV4I16]] %[[#V4I16R1]] %[[#V4I16ConstOne]] %[[#V4I16ConstZero]]
; CHECK: %[[#SelectV4I16R2:]] = OpSelect %[[#TypeV4I16]] %[[#V4I16R2]] %[[#V4I16ConstMinusOne]] %[[#SelectV4I16R1]]
; CHECK: OpReturnValue %[[#SelectV4I16R2]] 
define range(i16 -1, 2) <4 x i16> @test_v4i16(<4 x i16> noundef %0, <4 x i16> noundef %1) {
  %3 = tail call <4 x i16> @llvm.scmp.v4i16.v4i16(<4 x i16> %0, <4 x i16> %1)
  ret <4 x i16> %3
}

; CHECK: OpFunction
; CHECK: %[[#V4I32R1:]] = OpSGreaterThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#V4I32R2:]] = OpSLessThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#SelectV4I32R1:]] = OpSelect %[[#TypeV4I32]] %[[#V4I32R1]] %[[#V4I32ConstOne]] %[[#V4I32ConstZero]]
; CHECK: %[[#SelectV4I32R2:]] = OpSelect %[[#TypeV4I32]] %[[#V4I32R2]] %[[#V4I32ConstMinusOne]] %[[#SelectV4I32R1]]
; CHECK: OpReturnValue %[[#SelectV4I32R2]] 
define range(i32 -1, 2) <4 x i32> @test_v4i32(<4 x i32> noundef %0, <4 x i32> noundef %1) {
  %3 = tail call <4 x i32> @llvm.scmp.v4i32.v4i32(<4 x i32> %0, <4 x i32> %1)
  ret <4 x i32> %3
}

; CHECK: OpFunction
; CHECK: %[[#V4I64R1:]] = OpSGreaterThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#V4I64R2:]] = OpSLessThan %[[#TypeVBool]] %[[#]] %[[#]]
; CHECK: %[[#SelectV4I64R1:]] = OpSelect %[[#TypeV4I64]] %[[#V4I64R1]] %[[#V4I64ConstOne]] %[[#V4I64ConstZero]]
; CHECK: %[[#SelectV4I64R2:]] = OpSelect %[[#TypeV4I64]] %[[#V4I64R2]] %[[#V4I64ConstMinusOne]] %[[#SelectV4I64R1]]
; CHECK: OpReturnValue %[[#SelectV4I64R2]] 
define range(i64 -1, 2) <4 x i64> @test_v4i64(<4 x i64> noundef %0, <4 x i64> noundef %1) {
  %3 = tail call <4 x i64> @llvm.scmp.v4i64.v4i64(<4 x i64> %0, <4 x i64> %1)
  ret <4 x i64> %3
}

; CHECK: OpFunction %[[#TypeI8]]
; CHECK: %[[#I8I32A:]] = OpFunctionParameter %[[#TypeI32]]
; CHECK: %[[#I8I32B:]] = OpFunctionParameter %[[#TypeI32]]
; CHECK: %[[#I8I32R1:]] = OpSGreaterThan %[[#TypeBool]] %[[#I8I32A]] %[[#I8I32B]]
; CHECK: %[[#I8I32R2:]] = OpSLessThan %[[#TypeBool]] %[[#I8I32A]] %[[#I8I32B]]
; CHECK: %[[#I8I32S1:]] = OpSelect %[[#TypeI8]] %[[#I8I32R1]] %[[#CmpI8ConstOne]] %[[#CmpI8ConstZero]]
; CHECK: %[[#I8I32S2:]] = OpSelect %[[#TypeI8]] %[[#I8I32R2]] %[[#CmpI8ConstMinusOne]] %[[#I8I32S1]]
; CHECK: OpReturnValue %[[#I8I32S2]]
define i8 @test_i8_i32(i32 %a, i32 %b) {
  %r = tail call i8 @llvm.scmp.i8.i32(i32 %a, i32 %b)
  ret i8 %r
}

; CHECK: OpFunction %[[#TypeV4I64]]
; CHECK: %[[#V4I64V4I16A:]] = OpFunctionParameter %[[#TypeV4I16]]
; CHECK: %[[#V4I64V4I16B:]] = OpFunctionParameter %[[#TypeV4I16]]
; CHECK: %[[#V4I64V4I16R1:]] = OpSGreaterThan %[[#TypeVBool]] %[[#V4I64V4I16A]] %[[#V4I64V4I16B]]
; CHECK: %[[#V4I64V4I16R2:]] = OpSLessThan %[[#TypeVBool]] %[[#V4I64V4I16A]] %[[#V4I64V4I16B]]
; CHECK: %[[#V4I64V4I16S1:]] = OpSelect %[[#TypeV4I64]] %[[#V4I64V4I16R1]] %[[#V4I64ConstOne]] %[[#V4I64ConstZero]]
; CHECK: %[[#V4I64V4I16S2:]] = OpSelect %[[#TypeV4I64]] %[[#V4I64V4I16R2]] %[[#V4I64ConstMinusOne]] %[[#V4I64V4I16S1]]
; CHECK: OpReturnValue %[[#V4I64V4I16S2]]
define <4 x i64> @test_v4i64_v4i16(<4 x i16> %a, <4 x i16> %b) {
  %r = tail call <4 x i64> @llvm.scmp.v4i64.v4i16(<4 x i16> %a, <4 x i16> %b)
  ret <4 x i64> %r
}

; CHECK: OpFunction %[[#TypeI8]]
; CHECK: %[[#I8I1A:]] = OpFunctionParameter %[[#TypeBool]]
; CHECK: %[[#I8I1B:]] = OpFunctionParameter %[[#TypeBool]]
; CHECK: %[[#I8I1ExtA:]] = OpSelect %[[#TypeI8]] %[[#I8I1A]] %[[#CmpI8ConstMinusOne]] %[[#CmpI8ConstZero]]
; CHECK: %[[#I8I1ExtB:]] = OpSelect %[[#TypeI8]] %[[#I8I1B]] %[[#CmpI8ConstMinusOne]] %[[#CmpI8ConstZero]]
; CHECK: %[[#I8I1R1:]] = OpSGreaterThan %[[#TypeBool]] %[[#I8I1ExtA]] %[[#I8I1ExtB]]
; CHECK: %[[#I8I1R2:]] = OpSLessThan %[[#TypeBool]] %[[#I8I1ExtA]] %[[#I8I1ExtB]]
; CHECK: %[[#I8I1S1:]] = OpSelect %[[#TypeI8]] %[[#I8I1R1]] %[[#CmpI8ConstOne]] %[[#CmpI8ConstZero]]
; CHECK: %[[#I8I1S2:]] = OpSelect %[[#TypeI8]] %[[#I8I1R2]] %[[#CmpI8ConstMinusOne]] %[[#I8I1S1]]
; CHECK: OpReturnValue %[[#I8I1S2]]
define i8 @test_i8_i1(i1 %a, i1 %b) {
  %r = tail call i8 @llvm.scmp.i8.i1(i1 %a, i1 %b)
  ret i8 %r
}

; CHECK: OpFunction %[[#TypeV4I8]]
; CHECK: %[[#V4I8V4I1A:]] = OpFunctionParameter %[[#TypeVBool]]
; CHECK: %[[#V4I8V4I1B:]] = OpFunctionParameter %[[#TypeVBool]]
; CHECK: %[[#V4I8V4I1ExtA:]] = OpSelect %[[#TypeV4I8]] %[[#V4I8V4I1A]] %[[#V4I8ConstMinusOne]] %[[#V4I8ConstZero]]
; CHECK: %[[#V4I8V4I1ExtB:]] = OpSelect %[[#TypeV4I8]] %[[#V4I8V4I1B]] %[[#V4I8ConstMinusOne]] %[[#V4I8ConstZero]]
; CHECK: %[[#V4I8V4I1R1:]] = OpSGreaterThan %[[#TypeVBool]] %[[#V4I8V4I1ExtA]] %[[#V4I8V4I1ExtB]]
; CHECK: %[[#V4I8V4I1R2:]] = OpSLessThan %[[#TypeVBool]] %[[#V4I8V4I1ExtA]] %[[#V4I8V4I1ExtB]]
; CHECK: %[[#V4I8V4I1S1:]] = OpSelect %[[#TypeV4I8]] %[[#V4I8V4I1R1]] %[[#V4I8ConstOne]] %[[#V4I8ConstZero]]
; CHECK: %[[#V4I8V4I1S2:]] = OpSelect %[[#TypeV4I8]] %[[#V4I8V4I1R2]] %[[#V4I8ConstMinusOne]] %[[#V4I8V4I1S1]]
; CHECK: OpReturnValue %[[#V4I8V4I1S2]]
define <4 x i8> @test_v4i8_v4i1(<4 x i1> %a, <4 x i1> %b) {
  %r = tail call <4 x i8> @llvm.scmp.v4i8.v4i1(<4 x i1> %a, <4 x i1> %b)
  ret <4 x i8> %r
}

; LONGVEC: OpFunction %[[#LVTypeV8I32]]
; LONGVEC: %[[#LVR1:]] = OpSGreaterThan %[[#LVTypeV8Bool]] %[[#]] %[[#]]
; LONGVEC: %[[#LVR2:]] = OpSLessThan %[[#LVTypeV8Bool]] %[[#]] %[[#]]
; LONGVEC: %[[#LVS1:]] = OpSelect %[[#LVTypeV8I32]] %[[#LVR1]] %[[#]] %[[#]]
; LONGVEC: %[[#LVS2:]] = OpSelect %[[#LVTypeV8I32]] %[[#LVR2]] %[[#]] %[[#LVS1]]
; LONGVEC: OpReturnValue %[[#LVS2]]
define <8 x i32> @test_v8i32(<8 x i32> %a, <8 x i32> %b) {
  %r = tail call <8 x i32> @llvm.scmp.v8i32.v8i32(<8 x i32> %a, <8 x i32> %b)
  ret <8 x i32> %r
}

declare i8 @llvm.scmp.i8.i8(i8, i8)
declare i16 @llvm.scmp.i16.i16(i16, i16)
declare i32 @llvm.scmp.i32.i32(i32, i32)
declare i64 @llvm.scmp.i64.i64(i64, i64)
declare <4 x i8> @llvm.scmp.v4i8.v4i8(<4 x i8>, <4 x i8>)
declare <4 x i16> @llvm.scmp.v4i16.v4i16(<4 x i16>, <4 x i16>)
declare <4 x i32> @llvm.scmp.v4i32.v4i32(<4 x i32>, <4 x i32>)
declare <4 x i64> @llvm.scmp.v4i64.v4i64(<4 x i64>, <4 x i64>)
declare i8 @llvm.scmp.i8.i32(i32, i32)
declare <4 x i64> @llvm.scmp.v4i64.v4i16(<4 x i16>, <4 x i16>)
declare <8 x i32> @llvm.scmp.v8i32.v8i32(<8 x i32>, <8 x i32>)
declare i8 @llvm.scmp.i8.i1(i1, i1)
declare <4 x i8> @llvm.scmp.v4i8.v4i1(<4 x i1>, <4 x i1>)
