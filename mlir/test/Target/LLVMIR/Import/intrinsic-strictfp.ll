; RUN: mlir-translate -import-llvm %s | FileCheck %s

; A strictfp call site of a floating-point intrinsic sets the op's `strictfp`
; attribute.

; CHECK-LABEL: llvm.func @strictfp_intrinsics(
define float @strictfp_intrinsics(float %x, i32 %n, <4 x float> %v) strictfp {
  ; CHECK: llvm.intr.fabs(%{{.*}}) strictfp : (f32) -> f32
  %1 = call float @llvm.fabs.f32(float %x) strictfp
  ; CHECK: llvm.intr.powi(%{{.*}}, %{{.*}}) strictfp : (f32, i32) -> f32
  %2 = call float @llvm.powi.f32.i32(float %1, i32 %n) strictfp
  ; CHECK: llvm.intr.frexp(%{{.*}}) strictfp : (f32) -> !llvm.struct<(f32, i32)>
  %3 = call { float, i32 } @llvm.frexp.f32.i32(float %2) strictfp
  ; CHECK: llvm.intr.lrint(%{{.*}}) strictfp : (f32) -> i32
  %4 = call i32 @llvm.lrint.i32.f32(float %2) strictfp
  ; CHECK: "llvm.intr.is.fpclass"(%{{.*}}) <{bit = 3 : i32, strictfp}> : (f32) -> i1
  %5 = call i1 @llvm.is.fpclass.f32(float %2, i32 3) strictfp
  ; CHECK: llvm.intr.vector.reduce.fadd(%{{.*}}, %{{.*}}) strictfp : (f32, vector<4xf32>) -> f32
  %6 = call float @llvm.vector.reduce.fadd.v4f32(float %2, <4 x float> %v) strictfp
  ; CHECK: llvm.intr.fabs(%{{.*}}) : (f32) -> f32
  %7 = call float @llvm.fabs.f32(float %6)
  ret float %7
}
