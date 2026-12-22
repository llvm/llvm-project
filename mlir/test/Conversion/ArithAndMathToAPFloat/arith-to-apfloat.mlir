// RUN: mlir-opt %s --convert-arith-to-apfloat -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL:   func.func private @_mlir_apfloat_add(i32, i64, i64, i32) -> i64

// CHECK-LABEL:   func.func @foo() -> f8E4M3FN {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 2.250000e+00 : f8E4M3FN
// CHECK:           return %[[CONSTANT_0]] : f8E4M3FN
// CHECK:         }

// CHECK-LABEL:   func.func @bar() -> f6E3M2FN {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 3.000000e+00 : f6E3M2FN
// CHECK:           return %[[CONSTANT_0]] : f6E3M2FN
// CHECK:         }

// Illustrate that both f8E4M3FN and f6E3M2FN calling the same _mlir_apfloat_add is fine
// because each gets its own semantics enum and gets bitcast/extui/trunci to its own width.
// CHECK-LABEL:   func.func @full_example() {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant 1.375000e+00 : f8E4M3FN
// CHECK:           %[[VAL_0:.*]] = call @foo() : () -> f8E4M3FN
// CHECK:           %[[RM_0:.*]] = arith.constant 1 : i32
// CHECK:           %[[BITCAST_0:.*]] = arith.bitcast %[[CONSTANT_0]] : f8E4M3FN to i8
// CHECK:           %[[EXTUI_0:.*]] = arith.extui %[[BITCAST_0]] : i8 to i64
// CHECK:           %[[BITCAST_1:.*]] = arith.bitcast %[[VAL_0]] : f8E4M3FN to i8
// CHECK:           %[[EXTUI_1:.*]] = arith.extui %[[BITCAST_1]] : i8 to i64
//                  // fltSemantics semantics for f8E4M3FN
// CHECK:           %[[CONSTANT_1:.*]] = arith.constant 11 : i32
// CHECK:           %[[VAL_1:.*]] = call @_mlir_apfloat_add(%[[CONSTANT_1]], %[[EXTUI_0]], %[[EXTUI_1]], %[[RM_0]]) : (i32, i64, i64, i32) -> i64
// CHECK:           %[[TRUNCI_0:.*]] = arith.trunci %[[VAL_1]] : i64 to i8
// CHECK:           %[[BITCAST_2:.*]] = arith.bitcast %[[TRUNCI_0]] : i8 to f8E4M3FN
// CHECK:           vector.print %[[BITCAST_2]] : f8E4M3FN

// CHECK:           %[[CONSTANT_2:.*]] = arith.constant 2.500000e+00 : f6E3M2FN
// CHECK:           %[[VAL_2:.*]] = call @bar() : () -> f6E3M2FN
// CHECK:           %[[RM_1:.*]] = arith.constant 1 : i32
// CHECK:           %[[BITCAST_3:.*]] = arith.bitcast %[[CONSTANT_2]] : f6E3M2FN to i6
// CHECK:           %[[EXTUI_2:.*]] = arith.extui %[[BITCAST_3]] : i6 to i64
// CHECK:           %[[BITCAST_4:.*]] = arith.bitcast %[[VAL_2]] : f6E3M2FN to i6
// CHECK:           %[[EXTUI_3:.*]] = arith.extui %[[BITCAST_4]] : i6 to i64
//                  // fltSemantics semantics for f6E3M2FN
// CHECK:           %[[CONSTANT_3:.*]] = arith.constant 17 : i32
// CHECK:           %[[VAL_3:.*]] = call @_mlir_apfloat_add(%[[CONSTANT_3]], %[[EXTUI_2]], %[[EXTUI_3]], %[[RM_1]]) : (i32, i64, i64, i32) -> i64
// CHECK:           %[[TRUNCI_1:.*]] = arith.trunci %[[VAL_3]] : i64 to i6
// CHECK:           %[[BITCAST_5:.*]] = arith.bitcast %[[TRUNCI_1]] : i6 to f6E3M2FN
// CHECK:           vector.print %[[BITCAST_5]] : f6E3M2FN
// CHECK:           return
// CHECK:         }

// Put rhs into separate function so that it won't be constant-folded.
func.func @foo() -> f8E4M3FN {
  %cst = arith.constant 2.2 : f8E4M3FN
  return %cst : f8E4M3FN
}

func.func @bar() -> f6E3M2FN {
  %cst = arith.constant 3.2 : f6E3M2FN
  return %cst : f6E3M2FN
}

func.func @full_example() {
  %a = arith.constant 1.4 : f8E4M3FN
  %b = func.call @foo() : () -> (f8E4M3FN)
  %c = arith.addf %a, %b : f8E4M3FN
  vector.print %c : f8E4M3FN

  %d = arith.constant 2.4 : f6E3M2FN
  %e = func.call @bar() : () -> (f6E3M2FN)
  %f = arith.addf %d, %e : f6E3M2FN
  vector.print %f : f6E3M2FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_add(i32, i64, i64, i32) -> i64
// CHECK: %[[rm:.*]] = arith.constant 1 : i32
// CHECK: %[[sem:.*]] = arith.constant 19 : i32
// CHECK: call @_mlir_apfloat_add(%[[sem]], %{{.*}}, %{{.*}}, %[[rm]]) : (i32, i64, i64, i32) -> i64
func.func @addf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.addf %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// Test decl collision (different type)
// expected-error@+1{{matched function '_mlir_apfloat_add' but with different type: '(i32, i32, f32) -> index' (expected '(i32, i64, i64, i32) -> i64')}}
func.func private @_mlir_apfloat_add(i32, i32, f32) -> index
func.func @addf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.addf %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_subtract(i32, i64, i64, i32) -> i64
// CHECK: %[[rm:.*]] = arith.constant 1 : i32
// CHECK: %[[sem:.*]] = arith.constant 19 : i32
// CHECK: call @_mlir_apfloat_subtract(%[[sem]], %{{.*}}, %{{.*}}, %[[rm]]) : (i32, i64, i64, i32) -> i64
func.func @subf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.subf %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_multiply(i32, i64, i64, i32) -> i64
// CHECK: %[[rm:.*]] = arith.constant 1 : i32
// CHECK: %[[sem:.*]] = arith.constant 19 : i32
// CHECK: call @_mlir_apfloat_multiply(%[[sem]], %{{.*}}, %{{.*}}, %[[rm]]) : (i32, i64, i64, i32) -> i64
func.func @subf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.mulf %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_divide(i32, i64, i64, i32) -> i64
// CHECK: %[[rm:.*]] = arith.constant 1 : i32
// CHECK: %[[sem:.*]] = arith.constant 19 : i32
// CHECK: call @_mlir_apfloat_divide(%[[sem]], %{{.*}}, %{{.*}}, %[[rm]]) : (i32, i64, i64, i32) -> i64
func.func @subf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.divf %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_remainder(i32, i64, i64) -> i64
// CHECK: %[[sem:.*]] = arith.constant 19 : i32
// CHECK: call @_mlir_apfloat_remainder(%[[sem]], %{{.*}}, %{{.*}}) : (i32, i64, i64) -> i64
func.func @remf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.remf %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_convert(i32, i32, i64, i32) -> i64
// CHECK: %[[rm:.*]] = arith.constant 1 : i32
// CHECK: %[[sem_in:.*]] = arith.constant 19 : i32
// CHECK: %[[sem_out:.*]] = arith.constant 2 : i32
// CHECK: call @_mlir_apfloat_convert(%[[sem_in]], %[[sem_out]], %{{.*}}, %[[rm]]) : (i32, i32, i64, i32) -> i64
func.func @extf(%arg0: f4E2M1FN) {
  %0 = arith.extf %arg0 : f4E2M1FN to f32
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_convert(i32, i32, i64, i32) -> i64
// CHECK: %[[rm:.*]] = arith.constant 1 : i32
// CHECK: %[[sem_in:.*]] = arith.constant 1 : i32
// CHECK: %[[sem_out:.*]] = arith.constant 19 : i32
// CHECK: call @_mlir_apfloat_convert(%[[sem_in]], %[[sem_out]], %{{.*}}, %[[rm]]) : (i32, i32, i64, i32) -> i64
func.func @truncf(%arg0: bf16) {
  %0 = arith.truncf %arg0 : bf16 to f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_convert_to_int(i32, i32, i1, i64) -> i64
// CHECK: %[[sem_in:.*]] = arith.constant 0 : i32
// CHECK: %[[out_width:.*]] = arith.constant 4 : i32
// CHECK: %[[is_unsigned:.*]] = arith.constant false
// CHECK: %[[res:.*]] = call @_mlir_apfloat_convert_to_int(%[[sem_in]], %[[out_width]], %[[is_unsigned]], %{{.*}}) : (i32, i32, i1, i64) -> i64
// CHECK: arith.trunci %[[res]] : i64 to i4
func.func @fptosi(%arg0: f16) {
  %0 = arith.fptosi %arg0 : f16 to i4
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_convert_to_int(i32, i32, i1, i64) -> i64
// CHECK: %[[sem_in:.*]] = arith.constant 0 : i32
// CHECK: %[[out_width:.*]] = arith.constant 4 : i32
// CHECK: %[[is_unsigned:.*]] = arith.constant true
// CHECK: %[[res:.*]] = call @_mlir_apfloat_convert_to_int(%[[sem_in]], %[[out_width]], %[[is_unsigned]], %{{.*}}) : (i32, i32, i1, i64) -> i64
// CHECK: arith.trunci %[[res]] : i64 to i4
func.func @fptoui(%arg0: f16) {
  %0 = arith.fptoui %arg0 : f16 to i4
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_convert_from_int(i32, i32, i1, i64) -> i64
// CHECK: %[[sem_out:.*]] = arith.constant 19 : i32
// CHECK: %[[in_width:.*]] = arith.constant 32 : i32
// CHECK: %[[is_unsigned:.*]] = arith.constant false
// CHECK: %[[res:.*]] = call @_mlir_apfloat_convert_from_int(%[[sem_out]], %[[in_width]], %[[is_unsigned]], %{{.*}}) : (i32, i32, i1, i64) -> i64
func.func @sitofp(%arg0: i32) {
  %0 = arith.sitofp %arg0 : i32 to f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_convert_from_int(i32, i32, i1, i64) -> i64
// CHECK: %[[sem_out:.*]] = arith.constant 19 : i32
// CHECK: %[[in_width:.*]] = arith.constant 32 : i32
// CHECK: %[[is_unsigned:.*]] = arith.constant true
// CHECK: %[[res:.*]] = call @_mlir_apfloat_convert_from_int(%[[sem_out]], %[[in_width]], %[[is_unsigned]], %{{.*}}) : (i32, i32, i1, i64) -> i64
func.func @uitofp(%arg0: i32) {
  %0 = arith.uitofp %arg0 : i32 to f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_compare(i32, i64, i64) -> i8
// CHECK: %[[sem:.*]] = arith.constant 19 : i32
// CHECK: %[[cmp:.*]] = call @_mlir_apfloat_compare(%[[sem]], %{{.*}}, %{{.*}}) : (i32, i64, i64) -> i8
// CHECK: %[[c3:.*]] = arith.constant 3 : i8
// CHECK: %[[is_unordered:.*]] = arith.cmpi eq, %[[cmp]], %[[c3]] : i8
// CHECK: %[[c0:.*]] = arith.constant 0 : i8
// CHECK: %[[is_lt:.*]] = arith.cmpi eq, %[[cmp]], %[[c0]] : i8
// CHECK: arith.ori %[[is_unordered]], %[[is_lt]] : i1
func.func @cmpf(%arg0: f4E2M1FN, %arg1: f4E2M1FN) {
  %0 = arith.cmpf "ult", %arg0, %arg1 : f4E2M1FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_neg(i32, i64) -> i64
// CHECK: %[[sem:.*]] = arith.constant 2 : i32
// CHECK: %[[res:.*]] = call @_mlir_apfloat_neg(%[[sem]], %{{.*}}) : (i32, i64) -> i64
func.func @negf(%arg0: f32) {
  %0 = arith.negf %arg0 : f32
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_flush_denormals(i32, i64) -> i64
// CHECK-LABEL: func.func @flush_denormals
// CHECK: %[[bc:.*]] = arith.bitcast %{{.*}} : f32 to i32
// CHECK: %[[ext:.*]] = arith.extui %[[bc]] : i32 to i64
// CHECK: %[[sem:.*]] = arith.constant 2 : i32
// CHECK: %[[res:.*]] = call @_mlir_apfloat_flush_denormals(%[[sem]], %[[ext]]) : (i32, i64) -> i64
// CHECK: %[[trunc:.*]] = arith.trunci %[[res]] : i64 to i32
// CHECK: arith.bitcast %[[trunc]] : i32 to f32
func.func @flush_denormals(%arg0: f32) {
  %0 = arith.flush_denormals %arg0 : f32
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_flush_denormals(i32, i64) -> i64
// CHECK-LABEL: func.func @flush_denormals_f8
// CHECK: %[[sem:.*]] = arith.constant 11 : i32
// CHECK: call @_mlir_apfloat_flush_denormals(%[[sem]], %{{.*}}) : (i32, i64) -> i64
func.func @flush_denormals_f8(%arg0: f8E4M3FN) {
  %0 = arith.flush_denormals %arg0 : f8E4M3FN
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_minimum(i32, i64, i64) -> i64
// CHECK: %[[sem:.*]] = arith.constant 2 : i32
// CHECK: %[[res:.*]] = call @_mlir_apfloat_minimum(%[[sem]], %{{.*}}, %{{.*}}) : (i32, i64, i64) -> i64
func.func @minimumf(%arg0: f32, %arg1: f32) {
  %0 = arith.minimumf %arg0, %arg1 : f32
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_maximum(i32, i64, i64) -> i64
// CHECK: %[[sem:.*]] = arith.constant 2 : i32
// CHECK: %[[res:.*]] = call @_mlir_apfloat_maximum(%[[sem]], %{{.*}}, %{{.*}}) : (i32, i64, i64) -> i64
func.func @maximumf(%arg0: f32, %arg1: f32) {
  %0 = arith.maximumf %arg0, %arg1 : f32
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_minnum(i32, i64, i64) -> i64
// CHECK: %[[sem:.*]] = arith.constant 2 : i32
// CHECK: %[[res:.*]] = call @_mlir_apfloat_minnum(%[[sem]], %{{.*}}, %{{.*}}) : (i32, i64, i64) -> i64
func.func @minnumf(%arg0: f32, %arg1: f32) {
  %0 = arith.minnumf %arg0, %arg1 : f32
  return
}

// -----

// CHECK: func.func private @_mlir_apfloat_maxnum(i32, i64, i64) -> i64
// CHECK: %[[sem:.*]] = arith.constant 2 : i32
// CHECK: %[[res:.*]] = call @_mlir_apfloat_maxnum(%[[sem]], %{{.*}}, %{{.*}}) : (i32, i64, i64) -> i64
func.func @maxnumf(%arg0: f32, %arg1: f32) {
  %0 = arith.maxnumf %arg0, %arg1 : f32
  return
}

// -----

// CHECK-LABEL: func.func @unsupported_bitwidth
//       CHECK:   arith.addf {{.*}} : f128
//       CHECK:   arith.negf {{.*}} : f128
//       CHECK:   arith.cmpf {{.*}} : f128
//       CHECK:   arith.extf {{.*}} : f32 to f128
//       CHECK:   arith.truncf {{.*}} : f128 to f32
//       CHECK:   arith.fptosi {{.*}} : f128 to i32
//       CHECK:   arith.fptosi {{.*}} : f32 to i92
//       CHECK:   arith.sitofp {{.*}} : i1 to f128
//       CHECK:   arith.sitofp {{.*}} : i92 to f32
func.func @unsupported_bitwidth(%arg0: f128, %arg1: f128, %arg2: f32) {
  %0 = arith.addf %arg0, %arg1 : f128
  %1 = arith.negf %arg0 : f128
  %2 = arith.cmpf "ult", %arg0, %arg1 : f128
  %3 = arith.extf %arg2 : f32 to f128
  %4 = arith.truncf %arg0 : f128 to f32
  %5 = arith.fptosi %arg0 : f128 to i32
  %6 = arith.fptosi %arg2 : f32 to i92
  %7 = arith.sitofp %2 : i1 to f128
  %8 = arith.sitofp %6 : i92 to f32
  return
}

// -----

// CHECK-LABEL: func.func @addf_vector
//     CHECK-2:   vector.to_elements

//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   call
//       CHECK:   arith.trunci

//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   call
//       CHECK:   arith.trunci

//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   call
//       CHECK:   arith.trunci

//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   arith.bitcast
//       CHECK:   arith.extui
//       CHECK:   call
//       CHECK:   arith.trunci

//       CHECK:   vector.from_elements
func.func @addf_vector(%arg0: vector<4xf4E2M1FN>, %arg1: vector<4xf4E2M1FN>) {
  %0 = arith.addf %arg0, %arg1 : vector<4xf4E2M1FN>
  return
}

// -----

// f64 already has the width of the runtime's i64 bits: no extui / trunci.
// CHECK-LABEL: func.func @addf_f64(
//  CHECK-SAME:     %[[ARG0:.*]]: f64, %[[ARG1:.*]]: f64)
//       CHECK:   %[[RM:.*]] = arith.constant 1 : i32
//       CHECK:   %[[LHS:.*]] = arith.bitcast %[[ARG0]] : f64 to i64
//   CHECK-NOT:   arith.extui
//       CHECK:   %[[RHS:.*]] = arith.bitcast %[[ARG1]] : f64 to i64
//   CHECK-NOT:   arith.extui
//       CHECK:   %[[SEM:.*]] = arith.constant 3 : i32
//       CHECK:   %[[RES:.*]] = call @_mlir_apfloat_add(%[[SEM]], %[[LHS]], %[[RHS]], %[[RM]]) : (i32, i64, i64, i32) -> i64
//   CHECK-NOT:   arith.trunci
//       CHECK:   %[[OUT:.*]] = arith.bitcast %[[RES]] : i64 to f64
//       CHECK:   return %[[OUT]] : f64
func.func @addf_f64(%arg0: f64, %arg1: f64) -> f64 {
  %0 = arith.addf %arg0, %arg1 : f64
  return %0 : f64
}

// -----

// CHECK-LABEL: func.func @extf_to_f64(
//       CHECK:   %[[RES:.*]] = call @_mlir_apfloat_convert(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i32, i32, i64, i32) -> i64
//   CHECK-NOT:   arith.trunci
//       CHECK:   %[[OUT:.*]] = arith.bitcast %[[RES]] : i64 to f64
//       CHECK:   return %[[OUT]] : f64
func.func @extf_to_f64(%arg0: f32) -> f64 {
  %0 = arith.extf %arg0 : f32 to f64
  return %0 : f64
}

// -----

// CHECK-LABEL: func.func @truncf_from_f64(
//  CHECK-SAME:     %[[ARG0:.*]]: f64)
//       CHECK:   %[[BITS:.*]] = arith.bitcast %[[ARG0]] : f64 to i64
//   CHECK-NOT:   arith.extui
//       CHECK:   call @_mlir_apfloat_convert(%{{.*}}, %{{.*}}, %[[BITS]], %{{.*}}) : (i32, i32, i64, i32) -> i64
func.func @truncf_from_f64(%arg0: f64) -> f32 {
  %0 = arith.truncf %arg0 : f64 to f32
  return %0 : f32
}

// -----

// CHECK-LABEL: func.func @fptosi_to_i64(
//       CHECK:   %[[RES:.*]] = call @_mlir_apfloat_convert_to_int(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i32, i32, i1, i64) -> i64
//   CHECK-NOT:   arith.trunci
//       CHECK:   return %[[RES]] : i64
func.func @fptosi_to_i64(%arg0: f16) -> i64 {
  %0 = arith.fptosi %arg0 : f16 to i64
  return %0 : i64
}

// -----

// CHECK: func.func private @_mlir_apfloat_add(i32, i64, i64, i32) -> i64
// CHECK-LABEL: func.func @addf_rounding_modes
func.func @addf_rounding_modes(%arg0: f8E4M3FN, %arg1: f8E4M3FN) {
  // CHECK: %[[rm0:.*]] = arith.constant 0 : i32
  // CHECK: call @_mlir_apfloat_add(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm0]])
  %0 = arith.addf %arg0, %arg1 toward_zero : f8E4M3FN
  // CHECK: %[[rm1:.*]] = arith.constant 1 : i32
  // CHECK: call @_mlir_apfloat_add(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm1]])
  %1 = arith.addf %arg0, %arg1 to_nearest_even : f8E4M3FN
  // CHECK: %[[rm2:.*]] = arith.constant 2 : i32
  // CHECK: call @_mlir_apfloat_add(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm2]])
  %2 = arith.addf %arg0, %arg1 upward : f8E4M3FN
  // CHECK: %[[rm3:.*]] = arith.constant 3 : i32
  // CHECK: call @_mlir_apfloat_add(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm3]])
  %3 = arith.addf %arg0, %arg1 downward : f8E4M3FN
  // CHECK: %[[rm4:.*]] = arith.constant 4 : i32
  // CHECK: call @_mlir_apfloat_add(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm4]])
  %4 = arith.addf %arg0, %arg1 to_nearest_away : f8E4M3FN
  return
}

// -----

// CHECK-LABEL: func.func @other_ops_rounding_modes
func.func @other_ops_rounding_modes(%arg0: f8E4M3FN, %arg1: f8E4M3FN, %arg2: f32) {
  // CHECK: %[[rm_sub:.*]] = arith.constant 3 : i32
  // CHECK: call @_mlir_apfloat_subtract(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm_sub]])
  %0 = arith.subf %arg0, %arg1 downward : f8E4M3FN
  // CHECK: %[[rm_mul:.*]] = arith.constant 2 : i32
  // CHECK: call @_mlir_apfloat_multiply(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm_mul]])
  %1 = arith.mulf %arg0, %arg1 upward : f8E4M3FN
  // CHECK: %[[rm_div:.*]] = arith.constant 4 : i32
  // CHECK: call @_mlir_apfloat_divide(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm_div]])
  %2 = arith.divf %arg0, %arg1 to_nearest_away : f8E4M3FN
  // CHECK: %[[rm_trunc:.*]] = arith.constant 0 : i32
  // CHECK: call @_mlir_apfloat_convert(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm_trunc]])
  %3 = arith.truncf %arg2 toward_zero : f32 to f8E4M3FN
  return
}

// -----

// CHECK-LABEL: func.func @addf_vector_rounding_mode
// CHECK: %[[rm:.*]] = arith.constant 2 : i32
// CHECK-COUNT-4: call @_mlir_apfloat_add(%{{.*}}, %{{.*}}, %{{.*}}, %[[rm]])
func.func @addf_vector_rounding_mode(%arg0: vector<4xf4E2M1FN>, %arg1: vector<4xf4E2M1FN>) {
  %0 = arith.addf %arg0, %arg1 upward : vector<4xf4E2M1FN>
  return
}
