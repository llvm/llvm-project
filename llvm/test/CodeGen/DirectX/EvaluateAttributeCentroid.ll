; RUN: opt -S -dxil-op-lower %s | FileCheck %s
; RUN: opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-library %s | FileCheck %s

target triple = "dxil-pc-shadermodel6.3-pixel"

; CHECK-LABEL: define float @centroid_float
; CHECK: [[VALUE:%.*]] = call float @dx.op.evalCentroid.f32(i32 89, i32 2, i32 %row, i8 3)
; CHECK: ret float [[VALUE]]
define float @centroid_float(i32 %row) {
  %value = call float @llvm.dx.eval.centroid.f32(i32 2, i32 %row, i8 3)
  ret float %value
}

; CHECK-LABEL: define half @centroid_half
; CHECK: [[VALUE:%.*]] = call half @dx.op.evalCentroid.f16(i32 89, i32 0, i32 1, i8 2)
; CHECK: ret half [[VALUE]]
define half @centroid_half() {
  %value = call half @llvm.dx.eval.centroid.f16(i32 0, i32 1, i8 2)
  ret half %value
}
