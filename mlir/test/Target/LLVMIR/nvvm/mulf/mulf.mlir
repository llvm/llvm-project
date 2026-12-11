// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// f16 * f16 -> f16
llvm.func @fmul_f16_f16(%a : f16, %b : f16) -> f16 {
  // CHECK-LABEL: define half @fmul_f16_f16(half %0, half %1) {
  // CHECK-NEXT: %3 = call half @llvm.nvvm.fmul.f16(half %0, half %1, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %4 = call half @llvm.nvvm.fmul.f16(half %3, half %3, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %5 = call half @llvm.nvvm.fmul.ftz.f16(half %4, half %4, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %6 = call half @llvm.nvvm.fmul.sat.f16(half %5, half %5, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %7 = call half @llvm.nvvm.fmul.ftz.sat.f16(half %6, half %6, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: ret half %7
  // CHECK-NEXT: }
  %f1 = nvvm.mulf %a, %b : f16
  %f2 = nvvm.mulf %f1, %f1 rnd = <rn> : f16
  %f3 = nvvm.mulf %f2, %f2 rnd = <rn> ftz = true : f16
  %f4 = nvvm.mulf %f3, %f3 rnd = <rn> sat = <sat> : f16
  %f5 = nvvm.mulf %f4, %f4 rnd = <rn> sat = <sat> ftz = true : f16
  llvm.return %f5 : f16
}

// bf16 * bf16 -> bf16
llvm.func @fmul_bf16_bf16(%a : bf16, %b : bf16) -> bf16 {
  // CHECK-LABEL: define bfloat @fmul_bf16_bf16(bfloat %0, bfloat %1) {
  // CHECK-NEXT: %3 = call bfloat @llvm.nvvm.fmul.bf16(bfloat %0, bfloat %1, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %4 = call bfloat @llvm.nvvm.fmul.bf16(bfloat %3, bfloat %3, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: ret bfloat %4
  // CHECK-NEXT: }
  %f1 = nvvm.mulf %a, %b : bf16
  %f2 = nvvm.mulf %f1, %f1 rnd = <rn> : bf16
  llvm.return %f2 : bf16
}

// f32 * f32 -> f32
llvm.func @fmul_f32_f32(%a : f32, %b : f32) -> f32 {
  // CHECK-LABEL: define float @fmul_f32_f32(float %0, float %1) {
  // CHECK-NEXT: %3 = call float @llvm.nvvm.fmul.f32(float %0, float %1, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %4 = call float @llvm.nvvm.fmul.f32(float %3, float %3, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %5 = call float @llvm.nvvm.fmul.sat.f32(float %4, float %4, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %6 = call float @llvm.nvvm.fmul.ftz.f32(float %5, float %5, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %7 = call float @llvm.nvvm.fmul.ftz.sat.f32(float %6, float %6, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %8 = call float @llvm.nvvm.fmul.f32(float %7, float %7, /* rnd=rm */ i32 3, /* contractable= */ i1 false)
  // CHECK-NEXT: %9 = call float @llvm.nvvm.fmul.sat.f32(float %8, float %8, /* rnd=rm */ i32 3, /* contractable= */ i1 false)
  // CHECK-NEXT: %10 = call float @llvm.nvvm.fmul.ftz.f32(float %9, float %9, /* rnd=rm */ i32 3, /* contractable= */ i1 false)
  // CHECK-NEXT: %11 = call float @llvm.nvvm.fmul.ftz.sat.f32(float %10, float %10, /* rnd=rm */ i32 3, /* contractable= */ i1 false)
  // CHECK-NEXT: %12 = call float @llvm.nvvm.fmul.f32(float %11, float %11, /* rnd=rp */ i32 2, /* contractable= */ i1 false)
  // CHECK-NEXT: %13 = call float @llvm.nvvm.fmul.sat.f32(float %12, float %12, /* rnd=rp */ i32 2, /* contractable= */ i1 false)
  // CHECK-NEXT: %14 = call float @llvm.nvvm.fmul.ftz.f32(float %13, float %13, /* rnd=rp */ i32 2, /* contractable= */ i1 false)
  // CHECK-NEXT: %15 = call float @llvm.nvvm.fmul.ftz.sat.f32(float %14, float %14, /* rnd=rp */ i32 2, /* contractable= */ i1 false)
  // CHECK-NEXT: %16 = call float @llvm.nvvm.fmul.f32(float %15, float %15, /* rnd=rz */ i32 0, /* contractable= */ i1 false)
  // CHECK-NEXT: %17 = call float @llvm.nvvm.fmul.sat.f32(float %16, float %16, /* rnd=rz */ i32 0, /* contractable= */ i1 false)
  // CHECK-NEXT: %18 = call float @llvm.nvvm.fmul.ftz.f32(float %17, float %17, /* rnd=rz */ i32 0, /* contractable= */ i1 false)
  // CHECK-NEXT: %19 = call float @llvm.nvvm.fmul.ftz.sat.f32(float %18, float %18, /* rnd=rz */ i32 0, /* contractable= */ i1 false)
  // CHECK-NEXT: ret float %19
  // CHECK-NEXT: }
  %f1 = nvvm.mulf %a, %b : f32
  %f2 = nvvm.mulf %f1, %f1 rnd = <rn> : f32
  %f3 = nvvm.mulf %f2, %f2 rnd = <rn> sat = <sat> : f32
  %f4 = nvvm.mulf %f3, %f3 rnd = <rn> ftz = true : f32
  %f5 = nvvm.mulf %f4, %f4 rnd = <rn> sat = <sat> ftz = true : f32
  %f6 = nvvm.mulf %f5, %f5 rnd = <rm> : f32
  %f7 = nvvm.mulf %f6, %f6 rnd = <rm> sat = <sat> : f32
  %f8 = nvvm.mulf %f7, %f7 rnd = <rm> ftz = true : f32
  %f9 = nvvm.mulf %f8, %f8 rnd = <rm> sat = <sat> ftz = true : f32
  %f10 = nvvm.mulf %f9, %f9 rnd = <rp> : f32
  %f11 = nvvm.mulf %f10, %f10 rnd = <rp> sat = <sat> : f32
  %f12 = nvvm.mulf %f11, %f11 rnd = <rp> ftz = true : f32
  %f13 = nvvm.mulf %f12, %f12 rnd = <rp> sat = <sat> ftz = true : f32
  %f14 = nvvm.mulf %f13, %f13 rnd = <rz> : f32
  %f15 = nvvm.mulf %f14, %f14 rnd = <rz> sat = <sat> : f32
  %f16 = nvvm.mulf %f15, %f15 rnd = <rz> ftz = true : f32
  %f17 = nvvm.mulf %f16, %f16 rnd = <rz> sat = <sat> ftz = true : f32
  llvm.return %f17 : f32
}

// f64 * f64 -> f64
llvm.func @fmul_f64_f64(%a : f64, %b : f64) -> f64 {
  // CHECK-LABEL: define double @fmul_f64_f64(double %0, double %1) {
  // CHECK-NEXT: %3 = call double @llvm.nvvm.fmul.f64(double %0, double %1, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %4 = call double @llvm.nvvm.fmul.f64(double %3, double %3, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: %5 = call double @llvm.nvvm.fmul.f64(double %4, double %4, /* rnd=rm */ i32 3, /* contractable= */ i1 false)
  // CHECK-NEXT: %6 = call double @llvm.nvvm.fmul.f64(double %5, double %5, /* rnd=rp */ i32 2, /* contractable= */ i1 false)
  // CHECK-NEXT: %7 = call double @llvm.nvvm.fmul.f64(double %6, double %6, /* rnd=rz */ i32 0, /* contractable= */ i1 false)
  // CHECK-NEXT: ret double %7
  // CHECK-NEXT: }
  %f1 = nvvm.mulf %a, %b : f64
  %f2 = nvvm.mulf %f1, %f1 rnd = <rn> : f64
  %f3 = nvvm.mulf %f2, %f2 rnd = <rm> : f64
  %f4 = nvvm.mulf %f3, %f3 rnd = <rp> : f64
  %f5 = nvvm.mulf %f4, %f4 rnd = <rz> : f64
  llvm.return %f5 : f64
}
