// RUN: mlir-opt --convert-spirv-to-llvm %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' %s | FileCheck %s

// CHECK: llvm.func spir_funccc @printf(!llvm.ptr, ...) -> i32 attributes {no_unwind, will_return}

//===----------------------------------------------------------------------===//
// Unary floating-point OpenCL ops mapped to LLVM intrinsics
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @cl_unary_float
spirv.func @cl_unary_float(%arg0: f32, %arg1: vector<3xf32>) "None" {
  // CHECK: llvm.intr.ceil(%{{.*}}) : (f32) -> f32
  %0 = spirv.CL.ceil %arg0 : f32
  // CHECK: llvm.intr.cos(%{{.*}}) : (f32) -> f32
  %1 = spirv.CL.cos %arg0 : f32
  // CHECK: llvm.intr.exp(%{{.*}}) : (f32) -> f32
  %2 = spirv.CL.exp %arg0 : f32
  // CHECK: llvm.intr.exp2(%{{.*}}) : (f32) -> f32
  %3 = spirv.CL.exp2 %arg0 : f32
  // CHECK: llvm.intr.exp10(%{{.*}}) : (f32) -> f32
  %4 = spirv.CL.exp10 %arg0 : f32
  // CHECK: llvm.intr.fabs(%{{.*}}) : (f32) -> f32
  %5 = spirv.CL.fabs %arg0 : f32
  // CHECK: llvm.intr.floor(%{{.*}}) : (f32) -> f32
  %6 = spirv.CL.floor %arg0 : f32
  // CHECK: llvm.intr.log(%{{.*}}) : (f32) -> f32
  %7 = spirv.CL.log %arg0 : f32
  // CHECK: llvm.intr.log2(%{{.*}}) : (f32) -> f32
  %8 = spirv.CL.log2 %arg0 : f32
  // CHECK: llvm.intr.log10(%{{.*}}) : (f32) -> f32
  %9 = spirv.CL.log10 %arg0 : f32
  // CHECK: llvm.intr.rint(%{{.*}}) : (f32) -> f32
  %10 = spirv.CL.rint %arg0 : f32
  // CHECK: llvm.intr.round(%{{.*}}) : (f32) -> f32
  %11 = spirv.CL.round %arg0 : f32
  // CHECK: llvm.intr.sin(%{{.*}}) : (f32) -> f32
  %12 = spirv.CL.sin %arg0 : f32
  // CHECK: llvm.intr.sinh(%{{.*}}) : (f32) -> f32
  %13 = spirv.CL.sinh %arg0 : f32
  // CHECK: llvm.intr.cosh(%{{.*}}) : (f32) -> f32
  %14 = spirv.CL.cosh %arg0 : f32
  // CHECK: llvm.intr.tan(%{{.*}}) : (f32) -> f32
  %15 = spirv.CL.tan %arg0 : f32
  // CHECK: llvm.intr.tanh(%{{.*}}) : (f32) -> f32
  %16 = spirv.CL.tanh %arg0 : f32
  // CHECK: llvm.intr.asin(%{{.*}}) : (f32) -> f32
  %17 = spirv.CL.asin %arg0 : f32
  // CHECK: llvm.intr.acos(%{{.*}}) : (f32) -> f32
  %18 = spirv.CL.acos %arg0 : f32
  // CHECK: llvm.intr.atan(%{{.*}}) : (f32) -> f32
  %19 = spirv.CL.atan %arg0 : f32
  // CHECK: llvm.intr.sqrt(%{{.*}}) : (f32) -> f32
  %20 = spirv.CL.sqrt %arg0 : f32
  // CHECK: llvm.intr.trunc(%{{.*}}) : (f32) -> f32
  %21 = spirv.CL.trunc %arg0 : f32
  // CHECK: llvm.intr.sin(%{{.*}}) : (vector<3xf32>) -> vector<3xf32>
  %22 = spirv.CL.sin %arg1 : vector<3xf32>
  // CHECK: llvm.intr.sqrt(%{{.*}}) : (f32) -> f32
  %23 = spirv.CL.native_sqrt %arg0 : f32
  // CHECK: llvm.intr.sqrt(%{{.*}}) : (vector<3xf32>) -> vector<3xf32>
  %24 = spirv.CL.native_sqrt %arg1 : vector<3xf32>
  // CHECK: llvm.intr.cos(%{{.*}}) : (f32) -> f32
  %25 = spirv.CL.native_cos %arg0 : f32
  // CHECK: llvm.intr.exp(%{{.*}}) : (f32) -> f32
  %26 = spirv.CL.native_exp %arg0 : f32
  // CHECK: llvm.intr.exp2(%{{.*}}) : (f32) -> f32
  %27 = spirv.CL.native_exp2 %arg0 : f32
  // CHECK: llvm.intr.log(%{{.*}}) : (f32) -> f32
  %28 = spirv.CL.native_log %arg0 : f32
  // CHECK: llvm.intr.log2(%{{.*}}) : (f32) -> f32
  %29 = spirv.CL.native_log2 %arg0 : f32
  // CHECK: llvm.intr.log10(%{{.*}}) : (f32) -> f32
  %30 = spirv.CL.native_log10 %arg0 : f32
  // CHECK: llvm.intr.sin(%{{.*}}) : (f32) -> f32
  %31 = spirv.CL.native_sin %arg0 : f32
  spirv.Return
}

//===----------------------------------------------------------------------===//
// Binary floating-point OpenCL ops
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @cl_binary_float
spirv.func @cl_binary_float(%arg0: f32, %arg1: f32) "None" {
  // CHECK: llvm.intr.pow(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
  %0 = spirv.CL.pow %arg0, %arg1 : f32
  // CHECK: llvm.intr.atan2(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
  %1 = spirv.CL.atan2 %arg0, %arg1 : f32
  // CHECK: llvm.intr.maxnum(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
  %2 = spirv.CL.fmax %arg0, %arg1 : f32
  // CHECK: llvm.intr.minnum(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
  %3 = spirv.CL.fmin %arg0, %arg1 : f32
  // CHECK: llvm.intr.copysign(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
  %4 = spirv.CL.copysign %arg0, %arg1 : f32
  // CHECK: llvm.frem %{{.*}}, %{{.*}} : f32
  %5 = spirv.CL.fmod %arg0, %arg1 : f32
  spirv.Return
}

// CHECK-LABEL: @cl_ldexp
spirv.func @cl_ldexp(%arg0: f32, %arg1: i32) "None" {
  // CHECK: llvm.intr.ldexp(%{{.*}}, %{{.*}}) : (f32, i32) -> f32
  %0 = spirv.CL.ldexp %arg0, %arg1 : f32, i32 -> f32
  spirv.Return
}

//===----------------------------------------------------------------------===//
// Ternary FP OpenCL ops
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @cl_fma
spirv.func @cl_fma(%arg0: f32, %arg1: f32, %arg2: f32) "None" {
  // CHECK: llvm.intr.fma(%{{.*}}, %{{.*}}, %{{.*}}) : (f32, f32, f32) -> f32
  %0 = spirv.CL.fma %arg0, %arg1, %arg2 : f32
  spirv.Return
}

// CHECK-LABEL: @cl_mad
spirv.func @cl_mad(%arg0: f32, %arg1: vector<3xf16>) "None" {
  // CHECK: llvm.intr.fmuladd(%{{.*}}, %{{.*}}, %{{.*}}) : (f32, f32, f32) -> f32
  %0 = spirv.CL.mad %arg0, %arg0, %arg0 : f32
  // CHECK: llvm.intr.fmuladd(%{{.*}}, %{{.*}}, %{{.*}}) : (vector<3xf16>, vector<3xf16>, vector<3xf16>) -> vector<3xf16>
  %1 = spirv.CL.mad %arg1, %arg1, %arg1 : vector<3xf16>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// Integer OpenCL ops
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @cl_integer
spirv.func @cl_integer(%arg0: i32, %arg1: i32) "None" {
  // CHECK: llvm.intr.smax(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %0 = spirv.CL.s_max %arg0, %arg1 : i32
  // CHECK: llvm.intr.smin(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %1 = spirv.CL.s_min %arg0, %arg1 : i32
  // CHECK: llvm.intr.umax(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %2 = spirv.CL.u_max %arg0, %arg1 : i32
  // CHECK: llvm.intr.umin(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %3 = spirv.CL.u_min %arg0, %arg1 : i32
  // CHECK: "llvm.intr.abs"(%{{.*}}) <{is_int_min_poison = false}> : (i32) -> i32
  %4 = spirv.CL.s_abs %arg0 : i32
  // CHECK: llvm.intr.sadd.sat(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %5 = spirv.CL.s_add_sat %arg0, %arg1 : i32
  // CHECK: llvm.intr.uadd.sat(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %6 = spirv.CL.u_add_sat %arg0, %arg1 : i32
  // CHECK: llvm.intr.ssub.sat(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %7 = spirv.CL.s_sub_sat %arg0, %arg1 : i32
  // CHECK: llvm.intr.usub.sat(%{{.*}}, %{{.*}}) : (i32, i32) -> i32
  %8 = spirv.CL.u_sub_sat %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @cl_sat_vector
spirv.func @cl_sat_vector(%arg0: vector<3xi16>, %arg1: vector<3xi16>) "None" {
  // CHECK: llvm.intr.sadd.sat(%{{.*}}, %{{.*}}) : (vector<3xi16>, vector<3xi16>) -> vector<3xi16>
  %0 = spirv.CL.s_add_sat %arg0, %arg1 : vector<3xi16>
  // CHECK: llvm.intr.usub.sat(%{{.*}}, %{{.*}}) : (vector<3xi16>, vector<3xi16>) -> vector<3xi16>
  %1 = spirv.CL.u_sub_sat %arg0, %arg1 : vector<3xi16>
  spirv.Return
}

// CHECK-LABEL: @cl_s_abs_vector
spirv.func @cl_s_abs_vector(%arg0: vector<3xi16>) "None" {
  // CHECK: "llvm.intr.abs"(%{{.*}}) <{is_int_min_poison = false}> : (vector<3xi16>) -> vector<3xi16>
  %0 = spirv.CL.s_abs %arg0 : vector<3xi16>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.CL.rsqrt
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @rsqrt
spirv.func @rsqrt(%arg0: f32, %arg1: vector<3xf16>) "None" {
  // CHECK: %[[ONE:.*]] = llvm.mlir.constant(1.000000e+00 : f32) : f32
  // CHECK: %[[SQRT:.*]] = llvm.intr.sqrt(%{{.*}}) : (f32) -> f32
  // CHECK: llvm.fdiv %[[ONE]], %[[SQRT]] : f32
  %0 = spirv.CL.rsqrt %arg0 : f32
  // CHECK: %[[VONE:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<3xf16>) : vector<3xf16>
  // CHECK: %[[VSQRT:.*]] = llvm.intr.sqrt(%{{.*}}) : (vector<3xf16>) -> vector<3xf16>
  // CHECK: llvm.fdiv %[[VONE]], %[[VSQRT]] : vector<3xf16>
  %1 = spirv.CL.rsqrt %arg1 : vector<3xf16>
  spirv.Return
}

// CHECK-LABEL: @cl_count_zeros
spirv.func @cl_count_zeros(%arg0: i32, %arg1: vector<3xi16>) "None" {
  // CHECK: "llvm.intr.ctlz"(%{{.*}}) <{is_zero_poison = false}> : (i32) -> i32
  %0 = spirv.CL.clz %arg0 : i32
  // CHECK: "llvm.intr.cttz"(%{{.*}}) <{is_zero_poison = false}> : (vector<3xi16>) -> vector<3xi16>
  %1 = spirv.CL.ctz %arg1 : vector<3xi16>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// Clamp OpenCL ops
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @cl_clamp
spirv.func @cl_clamp(%arg0: f32, %arg1: i16, %arg2: vector<3xi32>) "None" {
  // CHECK: %[[FMAX:.*]] = llvm.intr.maxnum(%{{.*}}, %{{.*}}) : (f32, f32) -> f32
  // CHECK: llvm.intr.minnum(%[[FMAX]], %{{.*}}) : (f32, f32) -> f32
  %0 = spirv.CL.fclamp %arg0, %arg0, %arg0 : f32
  // CHECK: %[[SMAX:.*]] = llvm.intr.smax(%{{.*}}, %{{.*}}) : (i16, i16) -> i16
  // CHECK: llvm.intr.smin(%[[SMAX]], %{{.*}}) : (i16, i16) -> i16
  %1 = spirv.CL.s_clamp %arg1, %arg1, %arg1 : i16
  // CHECK: %[[UMAX:.*]] = llvm.intr.umax(%{{.*}}, %{{.*}}) : (vector<3xi32>, vector<3xi32>) -> vector<3xi32>
  // CHECK: llvm.intr.umin(%[[UMAX]], %{{.*}}) : (vector<3xi32>, vector<3xi32>) -> vector<3xi32>
  %2 = spirv.CL.u_clamp %arg2, %arg2, %arg2 : vector<3xi32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.CL.mix
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @mix_scalar
spirv.func @mix_scalar(%x: f32, %y: f32, %a: f32) "None" {
  // CHECK: %[[DIFF:.*]] = llvm.fsub %{{.*}}, %{{.*}} : f32
  // CHECK: llvm.intr.fma(%{{.*}}, %[[DIFF]], %{{.*}}) : (f32, f32, f32) -> f32
  %0 = spirv.CL.mix %x, %y, %a : f32
  spirv.Return
}

// CHECK-LABEL: @mix_vector
spirv.func @mix_vector(%x: vector<4xf32>, %y: vector<4xf32>, %a: vector<4xf32>) "None" {
  // CHECK: %[[DIFF:.*]] = llvm.fsub %{{.*}}, %{{.*}} : vector<4xf32>
  // CHECK: llvm.intr.fma(%{{.*}}, %[[DIFF]], %{{.*}}) : (vector<4xf32>, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
  %0 = spirv.CL.mix %x, %y, %a : vector<4xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.CL.fract
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fract_scalar
spirv.func @fract_scalar(%x: f32, %p: !spirv.ptr<f32, Function>) "None" {
  // CHECK: %[[FLOOR:.*]] = llvm.intr.floor(%[[X:.*]]) : (f32) -> f32
  // CHECK: llvm.store %[[FLOOR]], %{{.*}} : f32, !llvm.ptr
  // CHECK: %[[SUB:.*]] = llvm.fsub %[[X]], %[[FLOOR]] : f32
  // CHECK: %[[C:.*]] = llvm.mlir.constant(0.99999994 : f32) : f32
  // CHECK: %[[MIN:.*]] = llvm.intr.minimum(%[[SUB]], %[[C]]) : (f32, f32) -> f32
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
  // CHECK: %[[SZERO:.*]] = llvm.intr.copysign(%[[ZERO]], %[[X]]) : (f32, f32) -> f32
  // CHECK: %[[ISZI:.*]] = "llvm.intr.is.fpclass"(%[[X]]) <{bit = 612 : i32}> : (f32) -> i1
  // CHECK: llvm.select %[[ISZI]], %[[SZERO]], %[[MIN]] : i1, f32
  %0 = spirv.CL.fract %x, %p : f32, !spirv.ptr<f32, Function> -> f32
  spirv.Return
}

// CHECK-LABEL: @fract_vector
spirv.func @fract_vector(%x: vector<3xf16>, %p: !spirv.ptr<vector<3xf16>, CrossWorkgroup>) "None" {
  // CHECK: llvm.store %{{.*}}, %{{.*}} : vector<3xf16>, !llvm.ptr
  // CHECK: llvm.mlir.constant(dense<9.995110e-01> : vector<3xf16>) : vector<3xf16>
  // CHECK: %[[ISZI:.*]] = "llvm.intr.is.fpclass"(%{{.*}}) <{bit = 612 : i32}> : (vector<3xf16>) -> vector<3xi1>
  // CHECK: llvm.select %[[ISZI]], %{{.*}}, %{{.*}} : vector<3xi1>, vector<3xf16>
  %0 = spirv.CL.fract %x, %p : vector<3xf16>, !spirv.ptr<vector<3xf16>, CrossWorkgroup> -> vector<3xf16>
  spirv.Return
}

// CHECK-LABEL: @fract_f64
spirv.func @fract_f64(%x: f64, %p: !spirv.ptr<f64, Function>) "None" {
  // CHECK: llvm.mlir.constant(0.99999999999999988 : f64) : f64
  %0 = spirv.CL.fract %x, %p : f64, !spirv.ptr<f64, Function> -> f64
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.CL.sincos
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @sincos_scalar
spirv.func @sincos_scalar(%x: f32, %p: !spirv.ptr<f32, Function>) "None" {
  // CHECK: %[[SINCOS:.*]] = llvm.intr.sincos(%{{.*}}) : (f32) -> !llvm.struct<(f32, f32)>
  // CHECK: %[[SIN:.*]] = llvm.extractvalue %[[SINCOS]][0] : !llvm.struct<(f32, f32)>
  // CHECK: %[[COS:.*]] = llvm.extractvalue %[[SINCOS]][1] : !llvm.struct<(f32, f32)>
  // CHECK: llvm.store %[[COS]], %{{.*}} : f32, !llvm.ptr
  %0 = spirv.CL.sincos %x, %p : f32, !spirv.ptr<f32, Function> -> f32
  spirv.Return
}

// CHECK-LABEL: @sincos_vector
spirv.func @sincos_vector(%x: vector<3xf16>, %p: !spirv.ptr<vector<3xf16>, CrossWorkgroup>) "None" {
  // CHECK: %[[SINCOS:.*]] = llvm.intr.sincos(%{{.*}}) : (vector<3xf16>) -> !llvm.struct<(vector<3xf16>, vector<3xf16>)>
  // CHECK: %[[COS:.*]] = llvm.extractvalue %[[SINCOS]][1] : !llvm.struct<(vector<3xf16>, vector<3xf16>)>
  // CHECK: llvm.store %[[COS]], %{{.*}} : vector<3xf16>, !llvm.ptr
  %0 = spirv.CL.sincos %x, %p : vector<3xf16>, !spirv.ptr<vector<3xf16>, CrossWorkgroup> -> vector<3xf16>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.CL.printf
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @cl_printf
spirv.func @cl_printf(%fmt: !spirv.ptr<i8, UniformConstant>, %arg0: i32, %arg1: f32) "None" {
  // CHECK: llvm.call spir_funccc @printf(%{{.*}}, %{{.*}}, %{{.*}}) vararg(!llvm.func<i32 (ptr, ...)>) {no_unwind, will_return} : (!llvm.ptr, i32, f32) -> i32
  %0 = spirv.CL.printf %fmt %arg0, %arg1 : !spirv.ptr<i8, UniformConstant>, i32, f32 -> i32
  // CHECK: llvm.call spir_funccc @printf(%{{.*}}) vararg(!llvm.func<i32 (ptr, ...)>) {no_unwind, will_return} : (!llvm.ptr) -> i32
  %1 = spirv.CL.printf %fmt : !spirv.ptr<i8, UniformConstant> -> i32
  spirv.Return
}
