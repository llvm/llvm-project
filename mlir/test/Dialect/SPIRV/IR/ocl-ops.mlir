// RUN: mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

//===----------------------------------------------------------------------===//
// spirv.CL.exp
//===----------------------------------------------------------------------===//

func.func @exp(%arg0 : f32) -> () {
  // CHECK: spirv.CL.exp {{%.*}} : f32
  %2 = spirv.CL.exp %arg0 : f32
  return
}

func.func @expvec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.exp {{%.*}} : vector<3xf16>
  %2 = spirv.CL.exp %arg0 : vector<3xf16>
  return
}

// -----

func.func @exp(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %2 = spirv.CL.exp %arg0 : i32
  return
}

// -----

func.func @exp(%arg0 : vector<5xf32>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4}}
  %2 = spirv.CL.exp %arg0 : vector<5xf32>
  return
}

// -----

func.func @exp(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.exp %arg0, %arg1 : i32
  return
}

// -----

func.func @exp(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.exp %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.exp2
//===----------------------------------------------------------------------===//

func.func @exp2(%arg0 : f32) -> () {
  // CHECK: spirv.CL.exp2 {{%.*}} : f32
  %2 = spirv.CL.exp2 %arg0 : f32
  return
}

func.func @exp2vec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.exp2 {{%.*}} : vector<3xf16>
  %2 = spirv.CL.exp2 %arg0 : vector<3xf16>
  return
}

// -----

func.func @exp2(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %2 = spirv.CL.exp2 %arg0 : i32
  return
}

// -----

func.func @exp2(%arg0 : vector<5xf32>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4}}
  %2 = spirv.CL.exp2 %arg0 : vector<5xf32>
  return
}

// -----

func.func @exp2(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.exp2 %arg0, %arg1 : i32
  return
}

// -----

func.func @exp2(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.exp2 %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.exp10
//===----------------------------------------------------------------------===//

func.func @exp10(%arg0 : f32) -> () {
  // CHECK: spirv.CL.exp10 {{%.*}} : f32
  %2 = spirv.CL.exp10 %arg0 : f32
  return
}

func.func @exp10vec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.exp10 {{%.*}} : vector<3xf16>
  %2 = spirv.CL.exp10 %arg0 : vector<3xf16>
  return
}

// -----

func.func @exp10(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %2 = spirv.CL.exp10 %arg0 : i32
  return
}

// -----

func.func @exp10(%arg0 : vector<5xf32>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4}}
  %2 = spirv.CL.exp10 %arg0 : vector<5xf32>
  return
}

// -----

func.func @exp10(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.exp10 %arg0, %arg1 : i32
  return
}

// -----

func.func @exp10(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.exp10 %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.log2
//===----------------------------------------------------------------------===//

func.func @log2(%arg0 : f32) -> () {
  // CHECK: spirv.CL.log2 {{%.*}} : f32
  %2 = spirv.CL.log2 %arg0 : f32
  return
}

func.func @log2vec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.log2 {{%.*}} : vector<3xf16>
  %2 = spirv.CL.log2 %arg0 : vector<3xf16>
  return
}

// -----

func.func @log2(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %2 = spirv.CL.log2 %arg0 : i32
  return
}

// -----

func.func @log2(%arg0 : vector<5xf32>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4}}
  %2 = spirv.CL.log2 %arg0 : vector<5xf32>
  return
}

// -----

func.func @log2(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.log2 %arg0, %arg1 : i32
  return
}

// -----

func.func @log2(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.log2 %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.log10
//===----------------------------------------------------------------------===//

func.func @log10(%arg0 : f32) -> () {
  // CHECK: spirv.CL.log10 {{%.*}} : f32
  %2 = spirv.CL.log10 %arg0 : f32
  return
}

func.func @log10vec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.log10 {{%.*}} : vector<3xf16>
  %2 = spirv.CL.log10 %arg0 : vector<3xf16>
  return
}

// -----

func.func @log10(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %2 = spirv.CL.log10 %arg0 : i32
  return
}

// -----

func.func @log10(%arg0 : vector<5xf32>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4}}
  %2 = spirv.CL.log10 %arg0 : vector<5xf32>
  return
}

// -----

func.func @log10(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.log10 %arg0, %arg1 : i32
  return
}

// -----

func.func @log10(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.log10 %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.fabs
//===----------------------------------------------------------------------===//

func.func @fabs(%arg0 : f32) -> () {
  // CHECK: spirv.CL.fabs {{%.*}} : f32
  %2 = spirv.CL.fabs %arg0 : f32
  return
}

func.func @fabsvec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.fabs {{%.*}} : vector<3xf16>
  %2 = spirv.CL.fabs %arg0 : vector<3xf16>
  return
}

func.func @fabsf64(%arg0 : f64) -> () {
  // CHECK: spirv.CL.fabs {{%.*}} : f64
  %2 = spirv.CL.fabs %arg0 : f64
  return
}

// -----

func.func @fabs(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %2 = spirv.CL.fabs %arg0 : i32
  return
}

// -----

func.func @fabs(%arg0 : vector<5xf32>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4}}
  %2 = spirv.CL.fabs %arg0 : vector<5xf32>
  return
}

// -----

func.func @fabs(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.fabs %arg0, %arg1 : i32
  return
}

// -----

func.func @fabs(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.fabs %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.s_abs
//===----------------------------------------------------------------------===//

func.func @sabs(%arg0 : i32) -> () {
  // CHECK: spirv.CL.s_abs {{%.*}} : i32
  %2 = spirv.CL.s_abs %arg0 : i32
  return
}

func.func @sabsvec(%arg0 : vector<3xi16>) -> () {
  // CHECK: spirv.CL.s_abs {{%.*}} : vector<3xi16>
  %2 = spirv.CL.s_abs %arg0 : vector<3xi16>
  return
}

func.func @sabsi64(%arg0 : i64) -> () {
  // CHECK: spirv.CL.s_abs {{%.*}} : i64
  %2 = spirv.CL.s_abs %arg0 : i64
  return
}

func.func @sabsi8(%arg0 : i8) -> () {
  // CHECK: spirv.CL.s_abs {{%.*}} : i8
  %2 = spirv.CL.s_abs %arg0 : i8
  return
}

// -----

func.func @sabs(%arg0 : f32) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values}}
  %2 = spirv.CL.s_abs %arg0 : f32
  return
}

// -----

func.func @sabs(%arg0 : vector<5xi32>) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values of length 2/3/4}}
  %2 = spirv.CL.s_abs %arg0 : vector<5xi32>
  return
}

// -----

func.func @sabs(%arg0 : i32, %arg1 : i32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.s_abs %arg0, %arg1 : i32
  return
}

// -----

func.func @sabs(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.s_abs %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.clz
//===----------------------------------------------------------------------===//

func.func @clz(%arg0 : i32) -> () {
  // CHECK: spirv.CL.clz {{%.*}} : i32
  %2 = spirv.CL.clz %arg0 : i32
  return
}

func.func @clzvec(%arg0 : vector<3xi16>) -> () {
  // CHECK: spirv.CL.clz {{%.*}} : vector<3xi16>
  %2 = spirv.CL.clz %arg0 : vector<3xi16>
  return
}

// -----

func.func @clz(%arg0 : f32) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values}}
  %2 = spirv.CL.clz %arg0 : f32
  return
}

// -----

func.func @clz(%arg0 : vector<5xi32>) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values of length 2/3/4}}
  %2 = spirv.CL.clz %arg0 : vector<5xi32>
  return
}

// -----

func.func @clz(%arg0 : i32, %arg1 : i32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.clz %arg0, %arg1 : i32
  return
}

// -----

func.func @clz(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.clz %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.ctz
//===----------------------------------------------------------------------===//

func.func @ctz(%arg0 : i32) -> () {
  // CHECK: spirv.CL.ctz {{%.*}} : i32
  %2 = spirv.CL.ctz %arg0 : i32
  return
}

func.func @ctzvec(%arg0 : vector<3xi16>) -> () {
  // CHECK: spirv.CL.ctz {{%.*}} : vector<3xi16>
  %2 = spirv.CL.ctz %arg0 : vector<3xi16>
  return
}

// -----

func.func @ctz(%arg0 : f32) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values}}
  %2 = spirv.CL.ctz %arg0 : f32
  return
}

// -----

func.func @ctz(%arg0 : vector<5xi32>) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values of length 2/3/4}}
  %2 = spirv.CL.ctz %arg0 : vector<5xi32>
  return
}

// -----

func.func @ctz(%arg0 : i32, %arg1 : i32) -> () {
  // expected-error @+1 {{expected ':'}}
  %2 = spirv.CL.ctz %arg0, %arg1 : i32
  return
}

// -----

func.func @ctz(%arg0 : i32) -> () {
  // expected-error @+1 {{expected non-function type}}
  %2 = spirv.CL.ctz %arg0 :
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.fma
//===----------------------------------------------------------------------===//

func.func @fma(%a : f32, %b : f32, %c : f32) -> () {
  // CHECK: spirv.CL.fma {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
  %2 = spirv.CL.fma %a, %b, %c : f32
  return
}

// -----

func.func @fma(%a : vector<3xf32>, %b : vector<3xf32>, %c : vector<3xf32>) -> () {
  // CHECK: spirv.CL.fma {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : vector<3xf32>
  %2 = spirv.CL.fma %a, %b, %c : vector<3xf32>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.mad
//===----------------------------------------------------------------------===//

func.func @mad(%a : f32, %b : f32, %c : f32) -> () {
  // CHECK: spirv.CL.mad {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
  %0 = spirv.CL.mad %a, %b, %c : f32
  return
}

// -----

func.func @mad(%a : vector<3xf16>, %b : vector<3xf16>, %c : vector<3xf16>) -> () {
  // CHECK: spirv.CL.mad {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : vector<3xf16>
  %0 = spirv.CL.mad %a, %b, %c : vector<3xf16>
  return
}

// -----

func.func @mad(%a : i32, %b : i32, %c : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %0 = spirv.CL.mad %a, %b, %c : i32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.mix
//===----------------------------------------------------------------------===//

func.func @mix(%a : f32, %b : f32, %c : f32) -> () {
  // CHECK: spirv.CL.mix {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
  %2 = spirv.CL.mix %a, %b, %c : f32
  return
}

// -----

func.func @mix(%a : vector<3xf32>, %b : vector<3xf32>, %c : vector<3xf32>) -> () {
  // CHECK: spirv.CL.mix {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : vector<3xf32>
  %2 = spirv.CL.mix %a, %b, %c : vector<3xf32>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.{f|s_|u_}clamp
//===----------------------------------------------------------------------===//

func.func @fclamp(%x : f32, %min : f32, %max : f32) -> () {
  // CHECK: spirv.CL.fclamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
  %2 = spirv.CL.fclamp %x, %min, %max : f32
  return
}

// -----

func.func @fclamp(%x : vector<3xf32>, %min : vector<3xf32>, %max : vector<3xf32>) -> () {
  // CHECK: spirv.CL.fclamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : vector<3xf32>
  %2 = spirv.CL.fclamp %x, %min, %max : vector<3xf32>
  return
}

// -----

func.func @sclamp(%x : i32, %min : i32, %max : i32) -> () {
  // CHECK: spirv.CL.s_clamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : i32
  %2 = spirv.CL.s_clamp %x, %min, %max : i32
  return
}

// -----

func.func @sclamp(%x : vector<3xi16>, %min : vector<3xi16>, %max : vector<3xi16>) -> () {
  // CHECK: spirv.CL.s_clamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : vector<3xi16>
  %2 = spirv.CL.s_clamp %x, %min, %max : vector<3xi16>
  return
}

// -----

func.func @uclamp(%x : i32, %min : i32, %max : i32) -> () {
  // CHECK: spirv.CL.u_clamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : i32
  %2 = spirv.CL.u_clamp %x, %min, %max : i32
  return
}

// -----

func.func @uclamp(%x : vector<3xi16>, %min : vector<3xi16>, %max : vector<3xi16>) -> () {
  // CHECK: spirv.CL.u_clamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : vector<3xi16>
  %2 = spirv.CL.u_clamp %x, %min, %max : vector<3xi16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.{F|S|U}{Max|Min}
//===----------------------------------------------------------------------===//

func.func @fmaxmin(%arg0 : f32, %arg1 : f32) {
  // CHECK: spirv.CL.fmax {{%.*}}, {{%.*}} : f32
  %1 = spirv.CL.fmax %arg0, %arg1 : f32
  // CHECK: spirv.CL.fmin {{%.*}}, {{%.*}} : f32
  %2 = spirv.CL.fmin %arg0, %arg1 : f32
  // CHECK: spirv.CL.fmax_common {{%.*}}, {{%.*}} : f32
  %3 = spirv.CL.fmax_common %arg0, %arg1 : f32
  // CHECK: spirv.CL.fmin_common {{%.*}}, {{%.*}} : f32
  %4 = spirv.CL.fmin_common %arg0, %arg1 : f32
  return
}

func.func @fmaxminvec(%arg0 : vector<3xf16>, %arg1 : vector<3xf16>) {
  // CHECK: spirv.CL.fmax {{%.*}}, {{%.*}} : vector<3xf16>
  %1 = spirv.CL.fmax %arg0, %arg1 : vector<3xf16>
  // CHECK: spirv.CL.fmin {{%.*}}, {{%.*}} : vector<3xf16>
  %2 = spirv.CL.fmin %arg0, %arg1 : vector<3xf16>
  // CHECK: spirv.CL.fmax_common {{%.*}}, {{%.*}} : vector<3xf16>
  %3 = spirv.CL.fmax_common %arg0, %arg1 : vector<3xf16>
  // CHECK: spirv.CL.fmin_common {{%.*}}, {{%.*}} : vector<3xf16>
  %4 = spirv.CL.fmin_common %arg0, %arg1 : vector<3xf16>
  return
}

func.func @fmaxminf64(%arg0 : f64, %arg1 : f64) {
  // CHECK: spirv.CL.fmax {{%.*}}, {{%.*}} : f64
  %1 = spirv.CL.fmax %arg0, %arg1 : f64
  // CHECK: spirv.CL.fmin {{%.*}}, {{%.*}} : f64
  %2 = spirv.CL.fmin %arg0, %arg1 : f64
  return
}

func.func @iminmax(%arg0: i32, %arg1: i32) {
  // CHECK: spirv.CL.s_max {{%.*}}, {{%.*}} : i32
  %1 = spirv.CL.s_max %arg0, %arg1 : i32
  // CHECK: spirv.CL.u_max {{%.*}}, {{%.*}} : i32
  %2 = spirv.CL.u_max %arg0, %arg1 : i32
  // CHECK: spirv.CL.s_min {{%.*}}, {{%.*}} : i32
  %3 = spirv.CL.s_min %arg0, %arg1 : i32
  // CHECK: spirv.CL.u_min {{%.*}}, {{%.*}} : i32
  %4 = spirv.CL.u_min %arg0, %arg1 : i32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.{s_|u_}{add|sub}_sat
//===----------------------------------------------------------------------===//

func.func @addsubsat(%arg0: i32, %arg1: i32) {
  // CHECK: spirv.CL.s_add_sat {{%.*}}, {{%.*}} : i32
  %1 = spirv.CL.s_add_sat %arg0, %arg1 : i32
  // CHECK: spirv.CL.u_add_sat {{%.*}}, {{%.*}} : i32
  %2 = spirv.CL.u_add_sat %arg0, %arg1 : i32
  // CHECK: spirv.CL.s_sub_sat {{%.*}}, {{%.*}} : i32
  %3 = spirv.CL.s_sub_sat %arg0, %arg1 : i32
  // CHECK: spirv.CL.u_sub_sat {{%.*}}, {{%.*}} : i32
  %4 = spirv.CL.u_sub_sat %arg0, %arg1 : i32
  return
}

func.func @addsubsatvec(%arg0: vector<3xi16>, %arg1: vector<3xi16>) {
  // CHECK: spirv.CL.s_add_sat {{%.*}}, {{%.*}} : vector<3xi16>
  %1 = spirv.CL.s_add_sat %arg0, %arg1 : vector<3xi16>
  // CHECK: spirv.CL.u_add_sat {{%.*}}, {{%.*}} : vector<3xi16>
  %2 = spirv.CL.u_add_sat %arg0, %arg1 : vector<3xi16>
  // CHECK: spirv.CL.s_sub_sat {{%.*}}, {{%.*}} : vector<3xi16>
  %3 = spirv.CL.s_sub_sat %arg0, %arg1 : vector<3xi16>
  // CHECK: spirv.CL.u_sub_sat {{%.*}}, {{%.*}} : vector<3xi16>
  %4 = spirv.CL.u_sub_sat %arg0, %arg1 : vector<3xi16>
  return
}

// -----

func.func @addsat(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values}}
  %0 = spirv.CL.s_add_sat %arg0, %arg1 : f32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.rint
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @rint(
func.func @rint(%arg0 : f32) -> () {
  // CHECK: spirv.CL.rint {{%.*}} : f32
  %0 = spirv.CL.rint %arg0 : f32
  return
}

// CHECK-LABEL: func.func @rintvec(
func.func @rintvec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.rint {{%.*}} : vector<3xf16>
  %0 = spirv.CL.rint %arg0 : vector<3xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.trunc
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @trunc(
func.func @trunc(%arg0 : f32) -> () {
  // CHECK: spirv.CL.trunc {{%.*}} : f32
  %0 = spirv.CL.trunc %arg0 : f32
  return
}

// CHECK-LABEL: func.func @truncvec(
func.func @truncvec(%arg0 : vector<3xf16>) -> () {
  // CHECK: spirv.CL.trunc {{%.*}} : vector<3xf16>
  %0 = spirv.CL.trunc %arg0 : vector<3xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.printf
//===----------------------------------------------------------------------===//
// CHECK-LABEL: func.func @printf(
func.func @printf(%fmt : !spirv.ptr<i8, UniformConstant>, %arg1 : i32, %arg2 : i32) -> i32 {
  // CHECK: spirv.CL.printf {{%.*}} {{%.*}}, {{%.*}} : !spirv.ptr<i8, UniformConstant>, i32, i32 -> i32
  %0 = spirv.CL.printf %fmt %arg1, %arg2 : !spirv.ptr<i8, UniformConstant>, i32, i32 -> i32
  return %0 : i32
}

// -----

func.func @printf_i64_result(%fmt : !spirv.ptr<i8, UniformConstant>) -> () {
  // expected-error @+1 {{op result #0 must be Int32}}
  %0 = spirv.CL.printf %fmt : !spirv.ptr<i8, UniformConstant> -> i64
  return
}

// -----

func.func @printf_i32_format(%fmt : !spirv.ptr<i32, UniformConstant>) -> () {
  // expected-error @+1 {{op operand #0 must be pointer to 8-bit integer}}
  %0 = spirv.CL.printf %fmt : !spirv.ptr<i32, UniformConstant> -> i32
  return
}

// -----

func.func @tan(%arg0 : f32) -> () {
  // CHECK: spirv.CL.tan {{%.*}} : f32
  %2 = spirv.CL.tan %arg0 : f32
  return
}

// -----

func.func @tan(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.tan {{%.*}} : vector<4xf16>
  %2 = spirv.CL.tan %arg0 : vector<4xf16>
  return
}

// -----

func.func @atan(%arg0 : f32) -> () {
  // CHECK: spirv.CL.atan {{%.*}} : f32
  %2 = spirv.CL.atan %arg0 : f32
  return
}

// -----

func.func @atan(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.atan {{%.*}} : vector<4xf16>
  %2 = spirv.CL.atan %arg0 : vector<4xf16>
  return
}

// -----

func.func @atanh(%arg0 : f32) -> () {
  // CHECK: spirv.CL.atanh {{%.*}} : f32
  %2 = spirv.CL.atanh %arg0 : f32
  return
}

// -----

func.func @atanh(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.atanh {{%.*}} : vector<4xf16>
  %2 = spirv.CL.atanh %arg0 : vector<4xf16>
  return
}

// -----

func.func @sinh(%arg0 : f32) -> () {
  // CHECK: spirv.CL.sinh {{%.*}} : f32
  %2 = spirv.CL.sinh %arg0 : f32
  return
}

// -----

func.func @sinh(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.sinh {{%.*}} : vector<4xf16>
  %2 = spirv.CL.sinh %arg0 : vector<4xf16>
  return
}

// -----

func.func @cosh(%arg0 : f32) -> () {
  // CHECK: spirv.CL.cosh {{%.*}} : f32
  %2 = spirv.CL.cosh %arg0 : f32
  return
}

// -----

func.func @cosh(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.cosh {{%.*}} : vector<4xf16>
  %2 = spirv.CL.cosh %arg0 : vector<4xf16>
  return
}

// -----

func.func @erfc(%arg0 : f32) -> () {
  // CHECK: spirv.CL.erfc {{%.*}} : f32
  %2 = spirv.CL.erfc %arg0 : f32
  return
}

// -----

func.func @erfc(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.erfc {{%.*}} : vector<4xf16>
  %2 = spirv.CL.erfc %arg0 : vector<4xf16>
  return
}

// -----

func.func @asin(%arg0 : f32) -> () {
  // CHECK: spirv.CL.asin {{%.*}} : f32
  %2 = spirv.CL.asin %arg0 : f32
  return
}

// -----

func.func @asin(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.asin {{%.*}} : vector<4xf16>
  %2 = spirv.CL.asin %arg0 : vector<4xf16>
  return
}

// -----

func.func @asinh(%arg0 : f32) -> () {
  // CHECK: spirv.CL.asinh {{%.*}} : f32
  %2 = spirv.CL.asinh %arg0 : f32
  return
}

// -----

func.func @asinh(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.asinh {{%.*}} : vector<4xf16>
  %2 = spirv.CL.asinh %arg0 : vector<4xf16>
  return
}

// -----

func.func @acos(%arg0 : f32) -> () {
  // CHECK: spirv.CL.acos {{%.*}} : f32
  %2 = spirv.CL.acos %arg0 : f32
  return
}

// -----

func.func @acos(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.acos {{%.*}} : vector<4xf16>
  %2 = spirv.CL.acos %arg0 : vector<4xf16>
  return
}

// -----

func.func @acosh(%arg0 : f32) -> () {
  // CHECK: spirv.CL.acosh {{%.*}} : f32
  %2 = spirv.CL.acosh %arg0 : f32
  return
}

// -----

func.func @acosh(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.acosh {{%.*}} : vector<4xf16>
  %2 = spirv.CL.acosh %arg0 : vector<4xf16>
  return
}

// -----

func.func @cbrt(%arg0 : f32) -> () {
  // CHECK: spirv.CL.cbrt {{%.*}} : f32
  %2 = spirv.CL.cbrt %arg0 : f32
  return
}

// -----

func.func @cbrt(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.cbrt {{%.*}} : vector<4xf16>
  %2 = spirv.CL.cbrt %arg0 : vector<4xf16>
  return
}

// -----

func.func @atan2(%arg0 : f32, %arg1 : f32) -> () {
  // CHECK: spirv.CL.atan2 {{%.*}}, {{%.*}} : f32
  %2 = spirv.CL.atan2 %arg0, %arg1 : f32
  return
}

// -----

func.func @atan2(%arg0 : vector<4xf16>, %arg1 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.atan2 {{%.*}}, {{%.*}} : vector<4xf16>
  %2 = spirv.CL.atan2 %arg0, %arg1 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.fract
//===----------------------------------------------------------------------===//

func.func @fract(%arg0 : f32, %arg1 : !spirv.ptr<f32, Function>) -> () {
  // CHECK: {{%.*}} = spirv.CL.fract {{%.*}}, {{%.*}} : f32, !spirv.ptr<f32, Function> -> f32
  %0 = spirv.CL.fract %arg0, %arg1 : f32, !spirv.ptr<f32, Function> -> f32
  return
}

// -----

func.func @fract_vec(%arg0 : vector<3xf16>, %arg1 : !spirv.ptr<vector<3xf16>, CrossWorkgroup>) -> () {
  // CHECK: {{%.*}} = spirv.CL.fract {{%.*}}, {{%.*}} : vector<3xf16>, !spirv.ptr<vector<3xf16>, CrossWorkgroup> -> vector<3xf16>
  %0 = spirv.CL.fract %arg0, %arg1 : vector<3xf16>, !spirv.ptr<vector<3xf16>, CrossWorkgroup> -> vector<3xf16>
  return
}

// -----

func.func @fract_wrong_operand_type(%arg0 : i32, %arg1 : !spirv.ptr<i32, Function>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %0 = spirv.CL.fract %arg0, %arg1 : i32, !spirv.ptr<i32, Function> -> i32
  return
}

// -----

func.func @fract_ptr_not_pointer(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{op operand #1 must be any SPIR-V pointer type, but got 'f32'}}
  %0 = spirv.CL.fract %arg0, %arg1 : f32, f32 -> f32
  return
}

// -----

func.func @fract_wrong_pointee_type(%arg0 : f32, %arg1 : !spirv.ptr<f64, Function>) -> () {
  // expected-error @+1 {{op failed to verify that `x` type matches pointee type of `ptr`}}
  %0 = spirv.CL.fract %arg0, %arg1 : f32, !spirv.ptr<f64, Function> -> f32
  return
}

// -----

func.func @fract_wrong_result_type(%arg0 : f32, %arg1 : !spirv.ptr<f32, Function>) -> () {
  // expected-error @+1 {{op failed to verify that all of {x, result} have same type}}
  %0 = spirv.CL.fract %arg0, %arg1 : f32, !spirv.ptr<f32, Function> -> f64
  return
}

// -----

func.func @fract_invalid_Private(%arg0 : f32, %arg1 : !spirv.ptr<f32, Private>) -> () {
  // expected-error @+1 {{op failed to verify that `ptr` points to CrossWorkgroup or Workgroup or Function or Generic storage}}
  %0 = spirv.CL.fract %arg0, %arg1 : f32, !spirv.ptr<f32, Private> -> f32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.frexp
//===----------------------------------------------------------------------===//

func.func @frexp(%arg0 : f32, %arg1 : !spirv.ptr<i32, Function>) -> () {
  // CHECK: {{%.*}} = spirv.CL.frexp {{%.*}}, {{%.*}} : f32, !spirv.ptr<i32, Function> -> f32
  %0 = spirv.CL.frexp %arg0, %arg1 : f32, !spirv.ptr<i32, Function> -> f32
  return
}

// -----

func.func @frexp_vec(%arg0 : vector<3xf64>, %arg1 : !spirv.ptr<vector<3xi32>, Workgroup>) -> () {
  // CHECK: {{%.*}} = spirv.CL.frexp {{%.*}}, {{%.*}} : vector<3xf64>, !spirv.ptr<vector<3xi32>, Workgroup> -> vector<3xf64>
  %0 = spirv.CL.frexp %arg0, %arg1 : vector<3xf64>, !spirv.ptr<vector<3xi32>, Workgroup> -> vector<3xf64>
  return
}

// -----

func.func @frexp_wrong_operand_type(%arg0 : i32, %arg1 : !spirv.ptr<i32, Function>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %0 = spirv.CL.frexp %arg0, %arg1 : i32, !spirv.ptr<i32, Function> -> i32
  return
}

// -----

func.func @frexp_exp_not_pointer(%arg0 : f32, %arg1 : i32) -> () {
  // expected-error @+1 {{op operand #1 must be any SPIR-V pointer type, but got 'i32'}}
  %0 = spirv.CL.frexp %arg0, %arg1 : f32, i32 -> f32
  return
}

// -----

func.func @frexp_wrong_result_type(%arg0 : f32, %arg1 : !spirv.ptr<i32, Function>) -> () {
  // expected-error @+1 {{op failed to verify that all of {x, result} have same type}}
  %0 = spirv.CL.frexp %arg0, %arg1 : f32, !spirv.ptr<i32, Function> -> f64
  return
}

// -----

func.func @frexp_float_pointee(%arg0 : f32, %arg1 : !spirv.ptr<f32, Function>) -> () {
  // expected-error @+1 {{op exp must point to a 32-bit integer scalar or vector with the same number of components as x}}
  %0 = spirv.CL.frexp %arg0, %arg1 : f32, !spirv.ptr<f32, Function> -> f32
  return
}

// -----

func.func @frexp_i64_pointee(%arg0 : f64, %arg1 : !spirv.ptr<i64, Function>) -> () {
  // expected-error @+1 {{op exp must point to a 32-bit integer scalar or vector with the same number of components as x}}
  %0 = spirv.CL.frexp %arg0, %arg1 : f64, !spirv.ptr<i64, Function> -> f64
  return
}

// -----

func.func @frexp_vector_pointee_for_scalar(%arg0 : f32, %arg1 : !spirv.ptr<vector<2xi32>, Function>) -> () {
  // expected-error @+1 {{op exp must point to a 32-bit integer scalar or vector with the same number of components as x}}
  %0 = spirv.CL.frexp %arg0, %arg1 : f32, !spirv.ptr<vector<2xi32>, Function> -> f32
  return
}

// -----

func.func @frexp_wrong_pointee_count(%arg0 : vector<3xf32>, %arg1 : !spirv.ptr<vector<2xi32>, Function>) -> () {
  // expected-error @+1 {{op exp must point to a 32-bit integer scalar or vector with the same number of components as x}}
  %0 = spirv.CL.frexp %arg0, %arg1 : vector<3xf32>, !spirv.ptr<vector<2xi32>, Function> -> vector<3xf32>
  return
}

// -----

func.func @frexp_invalid_UniformConstant(%arg0 : f32, %arg1 : !spirv.ptr<i32, UniformConstant>) -> () {
  // expected-error @+1 {{op failed to verify that `exp` points to CrossWorkgroup or Workgroup or Function or Generic storage}}
  %0 = spirv.CL.frexp %arg0, %arg1 : f32, !spirv.ptr<i32, UniformConstant> -> f32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.ilogb
//===----------------------------------------------------------------------===//

func.func @ilogb(%arg0 : f32) -> () {
  // CHECK: {{%.*}} = spirv.CL.ilogb {{%.*}} : f32 -> i32
  %0 = spirv.CL.ilogb %arg0 : f32 -> i32
  return
}

// -----

func.func @ilogb_vec(%arg0 : vector<3xf16>) -> () {
  // CHECK: {{%.*}} = spirv.CL.ilogb {{%.*}} : vector<3xf16> -> vector<3xi32>
  %0 = spirv.CL.ilogb %arg0 : vector<3xf16> -> vector<3xi32>
  return
}

// -----

func.func @ilogb_wrong_operand_type(%arg0 : i32) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %0 = spirv.CL.ilogb %arg0 : i32 -> i32
  return
}

// -----

func.func @ilogb_wrong_result_type(%arg0 : f32) -> () {
  // expected-error @+1 {{op result #0 must be 32-bit integer or fixed-length vector of 32-bit integer values}}
  %0 = spirv.CL.ilogb %arg0 : f32 -> f32
  return
}

// -----

func.func @ilogb_wrong_result_width(%arg0 : f64) -> () {
  // expected-error @+1 {{op result #0 must be 32-bit integer or fixed-length vector of 32-bit integer values}}
  %0 = spirv.CL.ilogb %arg0 : f64 -> i64
  return
}

// -----

func.func @ilogb_wrong_result_width_vec(%arg0 : vector<3xf32>) -> () {
  // expected-error @+1 {{op result #0 must be 32-bit integer or fixed-length vector of 32-bit integer values}}
  %0 = spirv.CL.ilogb %arg0 : vector<3xf32> -> vector<3xi16>
  return
}

// -----

func.func @ilogb_wrong_shape_scalar(%arg0 : f32) -> () {
  // expected-error @+1 {{op requires the same shape for all operands and results}}
  %0 = spirv.CL.ilogb %arg0 : f32 -> vector<2xi32>
  return
}

// -----

func.func @ilogb_wrong_shape_vec_1(%arg0 : vector<3xf32>) -> () {
  // expected-error @+1 {{op requires the same shape for all operands and results}}
  %0 = spirv.CL.ilogb %arg0 : vector<3xf32> -> i32
  return
}

// -----

func.func @ilogb_wrong_shape_vec_2(%arg0 : vector<3xf32>) -> () {
  // expected-error @+1 {{op requires the same shape for all operands and results}}
  %0 = spirv.CL.ilogb %arg0 : vector<3xf32> -> vector<2xi32>
  return
}

// -----

func.func @ilogb_missing_result_type(%arg0 : f32) -> () {
  // expected-error @+1 {{expected '->'}}
  %0 = spirv.CL.ilogb %arg0 : f32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.ldexp
//===----------------------------------------------------------------------===//

func.func @ldexp(%arg0 : f32, %arg1 : i32) -> () {
  // CHECK: {{%.*}} = spirv.CL.ldexp {{%.*}}, {{%.*}} : f32, i32 -> f32
  %0 = spirv.CL.ldexp %arg0, %arg1 : f32, i32 -> f32
  return
}

// -----

func.func @ldexp_vec(%arg0 : vector<3xf32>, %arg1 : vector<3xi32>) -> () {
  // CHECK: {{%.*}} = spirv.CL.ldexp {{%.*}}, {{%.*}} : vector<3xf32>, vector<3xi32> -> vector<3xf32>
  %0 = spirv.CL.ldexp %arg0, %arg1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
  return
}

// -----

func.func @ldexp_wrong_type_scalar(%arg0 : f32, %arg1 : vector<2xi32>) -> () {
  // expected-error @+1 {{operands must both be scalars or vectors}}
  %0 = spirv.CL.ldexp %arg0, %arg1 : f32, vector<2xi32> -> f32
  return
}

// -----

func.func @ldexp_wrong_type_vec_1(%arg0 : vector<3xf32>, %arg1 : i32) -> () {
  // expected-error @+1 {{operands must both be scalars or vectors}}
  %0 = spirv.CL.ldexp %arg0, %arg1 : vector<3xf32>, i32 -> vector<3xf32>
  return
}

// -----

func.func @ldexp_wrong_type_vec_2(%arg0 : vector<3xf32>, %arg1 : vector<2xi32>) -> () {
  // expected-error @+1 {{operands must have the same number of elements}}
  %0 = spirv.CL.ldexp %arg0, %arg1 : vector<3xf32>, vector<2xi32> -> vector<3xf32>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.pown
//===----------------------------------------------------------------------===//

func.func @pown(%arg0 : f32, %arg1 : i32) -> () {
  // CHECK: {{%.*}} = spirv.CL.pown {{%.*}}, {{%.*}} : f32, i32 -> f32
  %0 = spirv.CL.pown %arg0, %arg1 : f32, i32 -> f32
  return
}

// -----

func.func @pown_vec(%arg0 : vector<3xf32>, %arg1 : vector<3xi32>) -> () {
  // CHECK: {{%.*}} = spirv.CL.pown {{%.*}}, {{%.*}} : vector<3xf32>, vector<3xi32> -> vector<3xf32>
  %0 = spirv.CL.pown %arg0, %arg1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
  return
}

// -----

func.func @pown_wrong_type_scalar(%arg0 : f32, %arg1 : vector<2xi32>) -> () {
  // expected-error @+1 {{operands must both be scalars or vectors}}
  %0 = spirv.CL.pown %arg0, %arg1 : f32, vector<2xi32> -> f32
  return
}

// -----

func.func @pown_wrong_type_vec(%arg0 : vector<3xf32>, %arg1 : vector<2xi32>) -> () {
  // expected-error @+1 {{operands must have the same number of elements}}
  %0 = spirv.CL.pown %arg0, %arg1 : vector<3xf32>, vector<2xi32> -> vector<3xf32>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.rootn
//===----------------------------------------------------------------------===//

func.func @rootn(%arg0 : f32, %arg1 : i32) -> () {
  // CHECK: {{%.*}} = spirv.CL.rootn {{%.*}}, {{%.*}} : f32, i32 -> f32
  %0 = spirv.CL.rootn %arg0, %arg1 : f32, i32 -> f32
  return
}

// -----

func.func @rootn_vec(%arg0 : vector<3xf32>, %arg1 : vector<3xi32>) -> () {
  // CHECK: {{%.*}} = spirv.CL.rootn {{%.*}}, {{%.*}} : vector<3xf32>, vector<3xi32> -> vector<3xf32>
  %0 = spirv.CL.rootn %arg0, %arg1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
  return
}

// -----

func.func @rootn_wrong_type_scalar(%arg0 : f32, %arg1 : vector<2xi32>) -> () {
  // expected-error @+1 {{operands must both be scalars or vectors}}
  %0 = spirv.CL.rootn %arg0, %arg1 : f32, vector<2xi32> -> f32
  return
}

// -----

func.func @rootn_wrong_type_vec(%arg0 : vector<3xf32>, %arg1 : vector<2xi32>) -> () {
  // expected-error @+1 {{operands must have the same number of elements}}
  %0 = spirv.CL.rootn %arg0, %arg1 : vector<3xf32>, vector<2xi32> -> vector<3xf32>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.sincos
//===----------------------------------------------------------------------===//

func.func @sincos(%arg0 : f32, %arg1 : !spirv.ptr<f32, Function>) -> () {
  // CHECK: {{%.*}} = spirv.CL.sincos {{%.*}}, {{%.*}} : f32, !spirv.ptr<f32, Function> -> f32
  %0 = spirv.CL.sincos %arg0, %arg1 : f32, !spirv.ptr<f32, Function> -> f32
  return
}

// -----

func.func @sincos_vec(%arg0 : vector<3xf16>, %arg1 : !spirv.ptr<vector<3xf16>, Function>) -> () {
  // CHECK: {{%.*}} = spirv.CL.sincos {{%.*}}, {{%.*}} : vector<3xf16>, !spirv.ptr<vector<3xf16>, Function> -> vector<3xf16>
  %0 = spirv.CL.sincos %arg0, %arg1 : vector<3xf16>, !spirv.ptr<vector<3xf16>, Function> -> vector<3xf16>
  return
}

// -----

func.func @sincos_wrong_operand_type(%arg0 : i32, %arg1 : !spirv.ptr<i32, Function>) -> () {
  // expected-error @+1 {{op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values}}
  %0 = spirv.CL.sincos %arg0, %arg1 : i32, !spirv.ptr<i32, Function> -> i32
  return
}

// -----

func.func @sincos_cosval_not_pointer(%arg0 : f32, %arg1 : f32) -> () {
  // expected-error @+1 {{op operand #1 must be any SPIR-V pointer type, but got 'f32'}}
  %0 = spirv.CL.sincos %arg0, %arg1 : f32, f32 -> f32
  return
}

// -----

func.func @sincos_wrong_pointee_type(%arg0 : f32, %arg1 : !spirv.ptr<f64, Function>) -> () {
  // expected-error @+1 {{op failed to verify that `x` type matches pointee type of `cosval`}}
  %0 = spirv.CL.sincos %arg0, %arg1 : f32, !spirv.ptr<f64, Function> -> f32
  return
}

// -----

func.func @sincos_wrong_pointee_shape(%arg0 : vector<3xf32>, %arg1 : !spirv.ptr<f32, Function>) -> () {
  // expected-error @+1 {{op failed to verify that `x` type matches pointee type of `cosval`}}
  %0 = spirv.CL.sincos %arg0, %arg1 : vector<3xf32>, !spirv.ptr<f32, Function> -> vector<3xf32>
  return
}

// -----

func.func @sincos_wrong_result_type(%arg0 : f32, %arg1 : !spirv.ptr<f32, Function>) -> () {
  // expected-error @+1 {{op failed to verify that all of {x, result} have same type}}
  %0 = spirv.CL.sincos %arg0, %arg1 : f32, !spirv.ptr<f32, Function> -> f64
  return
}

// -----

func.func @sincos_missing_cosval(%arg0 : f32) -> () {
  // expected-error @+1 {{expected ','}}
  %0 = spirv.CL.sincos %arg0 : f32 -> f32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.copysign
//===----------------------------------------------------------------------===//

func.func @copysign(%arg0 : f32, %arg1 : f32) -> () {
  // CHECK: spirv.CL.copysign {{%.*}}, {{%.*}} : f32
  %2 = spirv.CL.copysign %arg0, %arg1 : f32
  return
}

// -----

func.func @copysign(%arg0 : vector<4xf16>, %arg1 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.copysign {{%.*}}, {{%.*}} : vector<4xf16>
  %2 = spirv.CL.copysign %arg0, %arg1 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.expm1
//===----------------------------------------------------------------------===//

func.func @expm1(%arg0 : f32) -> () {
  // CHECK: spirv.CL.expm1 {{%.*}} : f32
  %2 = spirv.CL.expm1 %arg0 : f32
  return
}

// -----

func.func @expm1(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.expm1 {{%.*}} : vector<4xf16>
  %2 = spirv.CL.expm1 %arg0 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.fdim
//===----------------------------------------------------------------------===//

func.func @fdim(%arg0 : f32, %arg1 : f32) -> () {
  // CHECK: spirv.CL.fdim {{%.*}}, {{%.*}} : f32
  %2 = spirv.CL.fdim %arg0, %arg1 : f32
  return
}

// -----

func.func @fdim(%arg0 : vector<4xf16>, %arg1 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.fdim {{%.*}}, {{%.*}} : vector<4xf16>
  %2 = spirv.CL.fdim %arg0, %arg1 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.fmod
//===----------------------------------------------------------------------===//

func.func @fmod(%arg0 : f32, %arg1 : f32) -> () {
  // CHECK: spirv.CL.fmod {{%.*}}, {{%.*}} : f32
  %2 = spirv.CL.fmod %arg0, %arg1 : f32
  return
}

// -----

func.func @fmod(%arg0 : vector<4xf16>, %arg1 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.fmod {{%.*}}, {{%.*}} : vector<4xf16>
  %2 = spirv.CL.fmod %arg0, %arg1 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.hypot
//===----------------------------------------------------------------------===//

func.func @hypot(%arg0 : f32, %arg1 : f32) -> () {
  // CHECK: spirv.CL.hypot {{%.*}}, {{%.*}} : f32
  %2 = spirv.CL.hypot %arg0, %arg1 : f32
  return
}

// -----

func.func @hypot(%arg0 : vector<4xf16>, %arg1 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.hypot {{%.*}}, {{%.*}} : vector<4xf16>
  %2 = spirv.CL.hypot %arg0, %arg1 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.log1p
//===----------------------------------------------------------------------===//

func.func @log1p(%arg0 : f32) -> () {
  // CHECK: spirv.CL.log1p {{%.*}} : f32
  %2 = spirv.CL.log1p %arg0 : f32
  return
}

// -----

func.func @log1p(%arg0 : vector<4xf16>) -> () {
  // CHECK: spirv.CL.log1p {{%.*}} : vector<4xf16>
  %2 = spirv.CL.log1p %arg0 : vector<4xf16>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_cos
//===----------------------------------------------------------------------===//

func.func @native_cos(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_cos {{%.*}} : f32
  %0 = spirv.CL.native_cos %arg0 : f32
  return
}

// -----

func.func @native_cos(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_cos {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_cos %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_cos(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_cos %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_exp
//===----------------------------------------------------------------------===//

func.func @native_exp(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_exp {{%.*}} : f32
  %0 = spirv.CL.native_exp %arg0 : f32
  return
}

// -----

func.func @native_exp(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_exp {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_exp %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_exp(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_exp %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_exp2
//===----------------------------------------------------------------------===//

func.func @native_exp2(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_exp2 {{%.*}} : f32
  %0 = spirv.CL.native_exp2 %arg0 : f32
  return
}

// -----

func.func @native_exp2(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_exp2 {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_exp2 %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_exp2(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_exp2 %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_log
//===----------------------------------------------------------------------===//

func.func @native_log(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_log {{%.*}} : f32
  %0 = spirv.CL.native_log %arg0 : f32
  return
}

// -----

func.func @native_log(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_log {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_log %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_log(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_log %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_log2
//===----------------------------------------------------------------------===//

func.func @native_log2(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_log2 {{%.*}} : f32
  %0 = spirv.CL.native_log2 %arg0 : f32
  return
}

// -----

func.func @native_log2(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_log2 {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_log2 %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_log2(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_log2 %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_log10
//===----------------------------------------------------------------------===//

func.func @native_log10(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_log10 {{%.*}} : f32
  %0 = spirv.CL.native_log10 %arg0 : f32
  return
}

// -----

func.func @native_log10(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_log10 {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_log10 %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_log10(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_log10 %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_sin
//===----------------------------------------------------------------------===//

func.func @native_sin(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_sin {{%.*}} : f32
  %0 = spirv.CL.native_sin %arg0 : f32
  return
}

// -----

func.func @native_sin(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_sin {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_sin %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_sin(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_sin %arg0 : f16
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.native_sqrt
//===----------------------------------------------------------------------===//

func.func @native_sqrt(%arg0 : f32) -> () {
  // CHECK: spirv.CL.native_sqrt {{%.*}} : f32
  %0 = spirv.CL.native_sqrt %arg0 : f32
  return
}

// -----

func.func @native_sqrt(%arg0 : vector<4xf32>) -> () {
  // CHECK: spirv.CL.native_sqrt {{%.*}} : vector<4xf32>
  %0 = spirv.CL.native_sqrt %arg0 : vector<4xf32>
  return
}

// -----

func.func @native_sqrt(%arg0 : f16) -> () {
  // expected-error @+1 {{op operand #0 must be Float32 or fixed-length vector of Float32 values of length 2/3/4/8/16 of ranks 1, but got 'f16'}}
  %0 = spirv.CL.native_sqrt %arg0 : f16
  return
}

// -----

func.func @sincos_CrossWorkgroup(%x: f32, %p: !spirv.ptr<f32, CrossWorkgroup>) {
  // CHECK: spirv.CL.sincos {{%.*}}, {{%.*}} : f32, !spirv.ptr<f32, CrossWorkgroup> -> f32
  %0 = spirv.CL.sincos %x, %p : f32, !spirv.ptr<f32, CrossWorkgroup> -> f32
  return
}

// -----

func.func @sincos_Workgroup(%x: f32, %p: !spirv.ptr<f32, Workgroup>) {
  // CHECK: spirv.CL.sincos {{%.*}}, {{%.*}} : f32, !spirv.ptr<f32, Workgroup> -> f32
  %0 = spirv.CL.sincos %x, %p : f32, !spirv.ptr<f32, Workgroup> -> f32
  return
}

// -----

func.func @sincos_Generic(%x: f32, %p: !spirv.ptr<f32, Generic>) {
  // CHECK: spirv.CL.sincos {{%.*}}, {{%.*}} : f32, !spirv.ptr<f32, Generic> -> f32
  %0 = spirv.CL.sincos %x, %p : f32, !spirv.ptr<f32, Generic> -> f32
  return
}

// -----

func.func @sincos_invalid_UniformConstant(%x: f32, %p: !spirv.ptr<f32, UniformConstant>) {
  // expected-error @+1 {{op failed to verify that `cosval` points to CrossWorkgroup or Workgroup or Function or Generic storage}}
  %0 = spirv.CL.sincos %x, %p : f32, !spirv.ptr<f32, UniformConstant> -> f32
  return
}

// -----

func.func @sincos_invalid_Private(%x: f32, %p: !spirv.ptr<f32, Private>) {
  // expected-error @+1 {{op failed to verify that `cosval` points to CrossWorkgroup or Workgroup or Function or Generic storage}}
  %0 = spirv.CL.sincos %x, %p : f32, !spirv.ptr<f32, Private> -> f32
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.CL.vloadn
//===----------------------------------------------------------------------===//

func.func @vloadn(%offset: i64, %p: !spirv.ptr<f32, CrossWorkgroup>) {
  // CHECK: spirv.CL.vloadn {{%.*}}, {{%.*}}, 4 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
  %0 = spirv.CL.vloadn %offset, %p, 4 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
  return
}

// -----

func.func @vloadn_storage_classes(%offset: i32, %w: !spirv.ptr<i8, Workgroup>,
                                  %f: !spirv.ptr<f16, Function>,
                                  %u: !spirv.ptr<i64, UniformConstant>,
                                  %g: !spirv.ptr<f64, Generic>) {
  // CHECK: spirv.CL.vloadn {{%.*}}, {{%.*}}, 3 : i32, !spirv.ptr<i8, Workgroup> -> vector<3xi8>
  %0 = spirv.CL.vloadn %offset, %w, 3 : i32, !spirv.ptr<i8, Workgroup> -> vector<3xi8>
  // CHECK: spirv.CL.vloadn {{%.*}}, {{%.*}}, 8 : i32, !spirv.ptr<f16, Function> -> vector<8xf16>
  %1 = spirv.CL.vloadn %offset, %f, 8 : i32, !spirv.ptr<f16, Function> -> vector<8xf16>
  // CHECK: spirv.CL.vloadn {{%.*}}, {{%.*}}, 16 : i32, !spirv.ptr<i64, UniformConstant> -> vector<16xi64>
  %2 = spirv.CL.vloadn %offset, %u, 16 : i32, !spirv.ptr<i64, UniformConstant> -> vector<16xi64>
  // CHECK: spirv.CL.vloadn {{%.*}}, {{%.*}}, 2 : i32, !spirv.ptr<f64, Generic> -> vector<2xf64>
  %3 = spirv.CL.vloadn %offset, %g, 2 : i32, !spirv.ptr<f64, Generic> -> vector<2xf64>
  return
}

// -----

func.func @vloadn_invalid_Private(%offset: i64, %p: !spirv.ptr<f32, Private>) {
  // expected-error @+1 {{op failed to verify that `p` points to CrossWorkgroup or Workgroup or Function or UniformConstant or Generic storage}}
  %0 = spirv.CL.vloadn %offset, %p, 4 : i64, !spirv.ptr<f32, Private> -> vector<4xf32>
  return
}

// -----

func.func @vloadn_n_mismatch(%offset: i64, %p: !spirv.ptr<f32, CrossWorkgroup>) {
  // expected-error @+1 {{result component count must be equal to n}}
  %0 = spirv.CL.vloadn %offset, %p, 3 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
  return
}

// -----

func.func @vloadn_pointee_mismatch(%offset: i64, %p: !spirv.ptr<f64, CrossWorkgroup>) {
  // expected-error @+1 {{p must point to the result component type}}
  %0 = spirv.CL.vloadn %offset, %p, 4 : i64, !spirv.ptr<f64, CrossWorkgroup> -> vector<4xf32>
  return
}

// -----

func.func @vloadn_vector_pointee(%offset: i64, %p: !spirv.ptr<vector<4xf32>, CrossWorkgroup>) {
  // expected-error @+1 {{p must point to the result component type}}
  %0 = spirv.CL.vloadn %offset, %p, 4 : i64, !spirv.ptr<vector<4xf32>, CrossWorkgroup> -> vector<4xf32>
  return
}

// -----

func.func @vloadn_scalar_result(%offset: i64, %p: !spirv.ptr<f32, CrossWorkgroup>) {
  // expected-error @+1 {{invalid kind of type specified: expected builtin.vector, but found 'f32'}}
  %0 = spirv.CL.vloadn %offset, %p, 1 : i64, !spirv.ptr<f32, CrossWorkgroup> -> f32
  return
}

// -----

func.func @vloadn_invalid_offset(%offset: i16, %p: !spirv.ptr<f32, CrossWorkgroup>) {
  // expected-error @+1 {{op operand #0 must be 32/64-bit signless/unsigned integer}}
  %0 = spirv.CL.vloadn %offset, %p, 4 : i16, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
  return
}

// -----

spirv.module Physical32 OpenCL {
  spirv.func @vloadn_physical32(%offset: i32, %p: !spirv.ptr<f32, CrossWorkgroup>) "None" {
    // CHECK: spirv.CL.vloadn {{%.*}}, {{%.*}}, 4 : i32, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    %0 = spirv.CL.vloadn %offset, %p, 4 : i32, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    spirv.Return
  }
}

// -----

spirv.module Physical64 OpenCL {
  spirv.func @vloadn_invalid_offset_width(%offset: i32, %p: !spirv.ptr<f32, CrossWorkgroup>) "None" {
    // expected-error @+1 {{offset must be 64-bit for the module addressing model}}
    %0 = spirv.CL.vloadn %offset, %p, 4 : i32, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    spirv.Return
  }
}

// -----

spirv.module Logical OpenCL {
  spirv.func @vloadn_logical_addressing(%offset: i64, %p: !spirv.ptr<f32, CrossWorkgroup>) "None" {
    // expected-error @+1 {{requires Physical32 or Physical64 addressing model}}
    %0 = spirv.CL.vloadn %offset, %p, 4 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    spirv.Return
  }
}
