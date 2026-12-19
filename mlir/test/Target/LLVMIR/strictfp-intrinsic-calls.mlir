// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// In a function with strict floating-point semantics, every intrinsic call is
// marked `strictfp`, as LLVM requires.

// CHECK-LABEL: define float @strictfp_function(
llvm.func @strictfp_function(%x: f32, %dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> f32 attributes {strictfp} {
  // CHECK: call float @llvm.fabs.f32(float %{{.*}}) #[[$STRICT:[0-9]+]]
  %0 = llvm.intr.fabs(%x) : (f32) -> f32
  // CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i1 false) #[[$STRICT]]
  "llvm.intr.memcpy"(%dst, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  // CHECK: call float @llvm.experimental.constrained.fadd.f32({{.*}}) #[[$STRICT]]
  %1 = llvm.intr.experimental.constrained.fadd %0, %0 tonearest ignore : f32
  // CHECK: call float @callee(float %{{.*}}){{$}}
  %2 = llvm.call @callee(%1) : (f32) -> f32
  llvm.return %2 : f32
}

// CHECK-LABEL: define float @default_function(
llvm.func @default_function(%x: f32) -> f32 {
  // CHECK: call float @llvm.fabs.f32(float %{{.*}}){{$}}
  %0 = llvm.intr.fabs(%x) : (f32) -> f32
  llvm.return %0 : f32
}

llvm.func @callee(f32) -> f32

// CHECK: attributes #[[$STRICT]] = { strictfp }
