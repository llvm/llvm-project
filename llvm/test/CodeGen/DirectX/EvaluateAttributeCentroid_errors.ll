; RUN: not opt -S -dxil-op-lower %s 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-compute %s 2>&1 | FileCheck %s --check-prefix=STAGE

target triple = "dxil-pc-shadermodel6.3-pixel"

; TYPE: Cannot create EvalCentroid operation: Invalid overload type
define double @wrong_type() {
  %value = call double @llvm.dx.eval.centroid.f64(i32 0, i32 0, i8 0)
  ret double %value
}

; STAGE: Cannot create EvalCentroid operation: Invalid stage
define float @wrong_stage() {
  %value = call float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 0)
  ret float %value
}
