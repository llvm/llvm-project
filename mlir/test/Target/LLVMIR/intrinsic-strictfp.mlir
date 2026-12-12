// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// The `strictfp` attribute of a floating-point intrinsic op marks the call it
// translates to.

// CHECK-LABEL: define float @strictfp_intrinsics(
llvm.func @strictfp_intrinsics(%x: f32, %n: i32, %v: vector<4xf32>) -> f32 attributes {strictfp} {
  // CHECK: call float @llvm.fabs.f32(float %{{.*}}) #[[$STRICT:[0-9]+]]
  %0 = llvm.intr.fabs(%x) strictfp : (f32) -> f32
  // CHECK: call fast float @llvm.powi.f32.i32(float %{{.*}}, i32 %{{.*}}) #[[$STRICT]]
  %1 = llvm.intr.powi(%0, %n) fastmath<fast> strictfp : (f32, i32) -> f32
  // CHECK: call { float, i32 } @llvm.frexp.f32.i32(float %{{.*}}) #[[$STRICT]]
  %2 = llvm.intr.frexp(%1) strictfp : (f32) -> !llvm.struct<(f32, i32)>
  // CHECK: call i32 @llvm.lrint.i32.f32(float %{{.*}}) #[[$STRICT]]
  %3 = llvm.intr.lrint(%1) strictfp : (f32) -> i32
  // CHECK: call i1 @llvm.is.fpclass.f32(float %{{.*}}, {{.*}}i32 3) #[[$STRICT]]
  %4 = "llvm.intr.is.fpclass"(%1) <{bit = 3 : i32, strictfp}> : (f32) -> i1
  // CHECK: call float @llvm.vector.reduce.fadd.v4f32(float %{{.*}}, <4 x float> %{{.*}}) #[[$STRICT]]
  %5 = llvm.intr.vector.reduce.fadd(%1, %v) strictfp : (f32, vector<4xf32>) -> f32
  // CHECK: call float @llvm.fabs.f32(float %{{.*}}){{$}}
  %6 = llvm.intr.fabs(%5) : (f32) -> f32
  llvm.return %6 : f32
}

// CHECK: attributes #[[$STRICT]] = { strictfp }
