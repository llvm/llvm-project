; RUN: llc -mtriple=dxil-pc-shadermodel6.8-library -o - %s | FileCheck %s --check-prefixes=CHECK,CHECK-SCALAR
; RUN: llc -mtriple=dxil-pc-shadermodel6.9-library -o - %s | FileCheck %s --check-prefixes=CHECK,CHECK-VECTOR

; CHECK-LABEL: define <17 x float> @test_sin_float(
; CHECK-SCALAR-COUNT-17: call float @dx.op.unary.f32(i32 13, float {{.*}})
; CHECK-VECTOR: call <17 x float> @dx.op.unary.v17f32(i32 13, <17 x float> %a)
define <17 x float> @test_sin_float(<17 x float> %a) {
  %result = call <17 x float> @llvm.sin.v17f32(<17 x float> %a)
  ret <17 x float> %result
}

; CHECK-LABEL: define <17 x half> @test_sin_half(
; CHECK-SCALAR-COUNT-17: call half @dx.op.unary.f16(i32 13, half {{.*}})
; CHECK-VECTOR: call <17 x half> @dx.op.unary.v17f16(i32 13, <17 x half> %a)
define <17 x half> @test_sin_half(<17 x half> %a) {
  %result = call <17 x half> @llvm.sin.v17f16(<17 x half> %a)
  ret <17 x half> %result
}
declare <17 x float> @llvm.sin.v17f32(<17 x float>)
declare <17 x half> @llvm.sin.v17f16(<17 x half>)
