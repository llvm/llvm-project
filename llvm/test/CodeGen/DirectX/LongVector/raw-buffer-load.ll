; RUN: llc -mtriple=dxil-pc-shadermodel6.9-library -o - %s | FileCheck %s

; CHECK-DAG: %dx.types.ResRet.v7f32 = type { <7 x float>, i32 }
; CHECK-DAG: %dx.types.ResRet.v3f16 = type { <3 x half>, i32 }
; CHECK-DAG: %dx.types.ResRet.v5f64 = type { <5 x double>, i32 }
; CHECK-DAG: %dx.types.ResRet.v3i16 = type { <3 x i16>, i32 }
; CHECK-DAG: %dx.types.ResRet.v4i32 = type { <4 x i32>, i32 }
; CHECK-DAG: %dx.types.ResRet.v5i64 = type { <5 x i64>, i32 }

; CHECK-LABEL: define <7 x float> @load_float(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.v7f32 @dx.op.rawBufferVectorLoad.v7f32(i32 303, %dx.types.Handle %{{.*}}, i32 %index, i32 %offset, i32 4)
; CHECK: [[STATUS:%.*]] = extractvalue %dx.types.ResRet.v7f32 [[LOAD]], 1
; CHECK: [[CHECK:%.*]] = call i1 @dx.op.checkAccessFullyMapped.i32(i32 71, i32 [[STATUS]])
; CHECK: [[DATA:%.*]] = extractvalue %dx.types.ResRet.v7f32 [[LOAD]], 0
; CHECK: [[RESULT:%.*]] = select i1 [[CHECK]], <7 x float> [[DATA]], <7 x float> zeroinitializer
; CHECK: ret <7 x float> [[RESULT]]
define <7 x float> @load_float(i32 %index, i32 %offset) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", <7 x float>, 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr null)
  %load = call { <7 x float>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", <7 x float>, 0, 0) %buffer,
      i32 %index, i32 %offset)
  %data = extractvalue { <7 x float>, i1 } %load, 0
  %check = extractvalue { <7 x float>, i1 } %load, 1
  %result = select i1 %check, <7 x float> %data, <7 x float> zeroinitializer
  ret <7 x float> %result
}

; CHECK-LABEL: define <3 x half> @load_half(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.v3f16 @dx.op.rawBufferVectorLoad.v3f16(i32 303, %dx.types.Handle %{{.*}}, i32 %index, i32 undef, i32 2)
; CHECK-NOT: @dx.op.checkAccessFullyMapped
; CHECK: [[DATA:%.*]] = extractvalue %dx.types.ResRet.v3f16 [[LOAD]], 0
; CHECK: ret <3 x half> [[DATA]]
define <3 x half> @load_half(i32 %index) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", i8, 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 1, i32 1, i32 0, ptr null)
  %load = call { <3 x half>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", i8, 0, 0) %buffer, i32 %index, i32 poison)
  %data = extractvalue { <3 x half>, i1 } %load, 0
  ret <3 x half> %data
}

; CHECK-LABEL: define <5 x double> @load_double(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.v5f64 @dx.op.rawBufferVectorLoad.v5f64(i32 303, %dx.types.Handle %{{.*}}, i32 %index, i32 undef, i32 8)
; CHECK: [[DATA:%.*]] = extractvalue %dx.types.ResRet.v5f64 [[LOAD]], 0
; CHECK: ret <5 x double> [[DATA]]
define <5 x double> @load_double(i32 %index) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", i8, 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 2, i32 1, i32 0, ptr null)
  %load = call { <5 x double>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", i8, 0, 0) %buffer, i32 %index, i32 poison)
  %data = extractvalue { <5 x double>, i1 } %load, 0
  ret <5 x double> %data
}

; CHECK-LABEL: define <3 x i16> @load_i16(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.v3i16 @dx.op.rawBufferVectorLoad.v3i16(i32 303, %dx.types.Handle %{{.*}}, i32 %index, i32 0, i32 2)
; CHECK: [[DATA:%.*]] = extractvalue %dx.types.ResRet.v3i16 [[LOAD]], 0
; CHECK: ret <3 x i16> [[DATA]]
define <3 x i16> @load_i16(i32 %index) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", <4 x i16>, 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 3, i32 1, i32 0, ptr null)
  %load = call { <3 x i16>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", <4 x i16>, 0, 0) %buffer, i32 %index, i32 0)
  %data = extractvalue { <3 x i16>, i1 } %load, 0
  ret <3 x i16> %data
}

; CHECK-LABEL: define i1 @load_i32_status(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.v4i32 @dx.op.rawBufferVectorLoad.v4i32(i32 303, %dx.types.Handle %{{.*}}, i32 %index, i32 0, i32 4)
; CHECK: [[STATUS:%.*]] = extractvalue %dx.types.ResRet.v4i32 [[LOAD]], 1
; CHECK: [[CHECK:%.*]] = call i1 @dx.op.checkAccessFullyMapped.i32(i32 71, i32 [[STATUS]])
; CHECK-NOT: extractvalue %dx.types.ResRet.v4i32
; CHECK: ret i1 [[CHECK]]
define i1 @load_i32_status(i32 %index) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", <4 x i32>, 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 4, i32 1, i32 0, ptr null)
  %load = call { <4 x i32>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", <4 x i32>, 0, 0) %buffer, i32 %index, i32 0)
  %check = extractvalue { <4 x i32>, i1 } %load, 1
  ret i1 %check
}

; CHECK-LABEL: define <5 x i64> @load_i64(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.v5i64 @dx.op.rawBufferVectorLoad.v5i64(i32 303, %dx.types.Handle %{{.*}}, i32 %index, i32 8, i32 8)
; CHECK: [[DATA:%.*]] = extractvalue %dx.types.ResRet.v5i64 [[LOAD]], 0
; CHECK: ret <5 x i64> [[DATA]]
define <5 x i64> @load_i64(i32 %index) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", [6 x i64], 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 5, i32 1, i32 0, ptr null)
  %load = call { <5 x i64>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", [6 x i64], 0, 0) %buffer, i32 %index, i32 8)
  %data = extractvalue { <5 x i64>, i1 } %load, 0
  ret <5 x i64> %data
}

; CHECK-LABEL: define <1 x float> @load_single(
; CHECK: [[LOAD:%.*]] = call %dx.types.ResRet.f32 @dx.op.rawBufferLoad.f32(i32 139, %dx.types.Handle %{{.*}}, i32 %index, i32 0, i8 1, i32 4)
; CHECK: [[DATA:%.*]] = extractvalue %dx.types.ResRet.f32 [[LOAD]], 0
; CHECK: [[RESULT:%.*]] = insertelement <1 x float> poison, float [[DATA]], i64 0
; CHECK: ret <1 x float> [[RESULT]]
define <1 x float> @load_single(i32 %index) "hlsl.export" {
  %buffer = call target("dx.RawBuffer", float, 0, 0)
      @llvm.dx.resource.handlefrombinding(i32 0, i32 6, i32 1, i32 0, ptr null)
  %load = call { <1 x float>, i1 } @llvm.dx.resource.load.rawbuffer(
      target("dx.RawBuffer", float, 0, 0) %buffer, i32 %index, i32 0)
  %data = extractvalue { <1 x float>, i1 } %load, 0
  ret <1 x float> %data
}
