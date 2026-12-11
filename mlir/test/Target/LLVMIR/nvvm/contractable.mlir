// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// Contractable addf/subf/mulf lower to contractable fadd/fmul intrinsic calls
// with the contract flag.

llvm.func @contractable_f32(%a : f32, %b : f32, %c : f32) -> f32 {
  // CHECK-LABEL: define float @contractable_f32(float %0, float %1, float %2) {
  // CHECK-NEXT: %4 = call contract float @llvm.nvvm.fmul.ftz.f32(float %0, float %1, /* rnd=rn */ i32 1, /* contractable= */ i1 true)
  // CHECK-NEXT: %5 = call contract float @llvm.nvvm.fadd.ftz.f32(float %4, float %2, /* rnd=rn */ i32 1, /* contractable= */ i1 true)
  // CHECK-NEXT: %6 = fneg float %2
  // CHECK-NEXT: %7 = call contract float @llvm.nvvm.fadd.ftz.f32(float %5, float %6, /* rnd=rn */ i32 1, /* contractable= */ i1 true)
  // CHECK-NEXT: %8 = call float @llvm.nvvm.fadd.f32(float %7, float %2, /* rnd=rn */ i32 1, /* contractable= */ i1 false)
  // CHECK-NEXT: ret float %8
  %m = nvvm.mulf %a, %b ftz = true contractable = true : f32
  %s = nvvm.addf %m, %c ftz = true contractable = true : f32
  %t = nvvm.subf %s, %c rnd = <rn> ftz = true contractable = true : f32
  %u = nvvm.addf %t, %c contractable = false : f32
  llvm.return %u : f32
}

llvm.func @contractable_v2f32(%a : vector<2xf32>, %b : vector<2xf32>) -> vector<2xf32> {
  // CHECK-LABEL: define <2 x float> @contractable_v2f32(<2 x float> %0, <2 x float> %1) {
  // CHECK-NEXT: %3 = call contract <2 x float> @llvm.nvvm.fmul.ftz.v2f32(<2 x float> %0, <2 x float> %1, /* rnd=rn */ i32 1, /* contractable= */ i1 true)
  // CHECK-NEXT: ret <2 x float> %3
  %m = nvvm.mulf %a, %b ftz = true contractable = true : vector<2xf32>
  llvm.return %m : vector<2xf32>
}
