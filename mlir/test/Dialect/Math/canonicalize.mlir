// RUN: mlir-opt %s -canonicalize="test-convergence" | FileCheck %s

// CHECK-LABEL: @ceil_fold
// CHECK: %[[cst:.+]] = arith.constant 1.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @ceil_fold() -> f32 {
  %c = arith.constant 0.3 : f32
  %r = math.ceil %c : f32
  return %r : f32
}

// CHECK-LABEL: @ceil_fold2
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @ceil_fold2() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.ceil %c : f32
  return %r : f32
}

// CHECK-LABEL: @ceil_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
// CHECK-NEXT: %[[RES:.*]] = math.ceil %[[ARG]] : f32
// CHECK-NEXT: return %[[RES]]
func.func @ceil_fold_idempotent(%arg: f32) -> f32 {
  %0 = math.ceil %arg : f32
  %1 = math.ceil %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @log2_fold
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
  // CHECK: return %[[cst]]
func.func @log2_fold() -> f32 {
  %c = arith.constant 4.0 : f32
  %r = math.log2 %c : f32
  return %r : f32
}

// CHECK-LABEL: @log2_fold2
// CHECK: %[[cst:.+]] = arith.constant 0xFF800000 : f32
  // CHECK: return %[[cst]]
func.func @log2_fold2() -> f32 {
  %c = arith.constant 0.0 : f32
  %r = math.log2 %c : f32
  return %r : f32
}

// CHECK-LABEL: @log2_nofold2
// CHECK: %[[cst:.+]] = arith.constant -1.000000e+00 : f32
// CHECK:  %[[res:.+]] = math.log2 %[[cst]] : f32
  // CHECK: return %[[res]]
func.func @log2_nofold2() -> f32 {
  %c = arith.constant -1.0 : f32
  %r = math.log2 %c : f32
  return %r : f32
}

// CHECK-LABEL: @log2_fold_64
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f64
  // CHECK: return %[[cst]]
func.func @log2_fold_64() -> f64 {
  %c = arith.constant 4.0 : f64
  %r = math.log2 %c : f64
  return %r : f64
}

// CHECK-LABEL: @log2_fold2_64
// CHECK: %[[cst:.+]] = arith.constant 0xFFF0000000000000 : f64
  // CHECK: return %[[cst]]
func.func @log2_fold2_64() -> f64 {
  %c = arith.constant 0.0 : f64
  %r = math.log2 %c : f64
  return %r : f64
}

// CHECK-LABEL: @log2_nofold2_64
// CHECK: %[[cst:.+]] = arith.constant -1.000000e+00 : f64
// CHECK:  %[[res:.+]] = math.log2 %[[cst]] : f64
  // CHECK: return %[[res]]
func.func @log2_nofold2_64() -> f64 {
  %c = arith.constant -1.0 : f64
  %r = math.log2 %c : f64
  return %r : f64
}

// CHECK-LABEL: @log2_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 1.000000e+00, 1.58{{[0-9]+}}, 2.000000e+00]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @log2_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %0 = math.log2 %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @powf_fold
// CHECK: %[[cst:.+]] = arith.constant 4.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @powf_fold() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.powf %c, %c : f32
  return %r : f32
}

// CHECK-LABEL: @powf_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[1.000000e+00, 4.000000e+00, 9.000000e+00, 1.600000e+01]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @powf_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %v2 = arith.constant dense<[2.0, 2.0, 2.0, 2.0]> : vector<4xf32>
  %0 = math.powf %v1, %v2 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @rsqrt_fold
// CHECK: %[[cst:.+]] = arith.constant 5.000000e-01 : f32
// CHECK: return %[[cst]]
func.func @rsqrt_fold() -> f32 {
  %c = arith.constant 4.0 : f32
  %r = math.rsqrt %c : f32
  return %r : f32
}

// CHECK-LABEL: @rsqrt_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[1.000000e+00, 5.000000e-01]> : vector<2xf32>
// CHECK: return %[[cst]]
func.func @rsqrt_fold_vec() -> (vector<2xf32>) {
  %v1 = arith.constant dense<[1.0, 4.0]> : vector<2xf32>
  %0 = math.rsqrt %v1 : vector<2xf32>
  return %0 : vector<2xf32>
}

// CHECK-LABEL: @rsqrt_poison
//       CHECK:   %[[P:.*]] = ub.poison : f32
//       CHECK:   return %[[P]]
func.func @rsqrt_poison() -> f32 {
  %0 = ub.poison : f32
  %1 = math.rsqrt %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @sqrt_fold
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @sqrt_fold() -> f32 {
  %c = arith.constant 4.0 : f32
  %r = math.sqrt %c : f32
  return %r : f32
}

// CHECK-LABEL: @sqrt_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[1.000000e+00, 1.41{{[0-9]+}}, 1.73{{[0-9]+}}, 2.000000e+00]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @sqrt_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %0 = math.sqrt %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @abs_fold
// CHECK: %[[cst:.+]] = arith.constant 4.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @abs_fold() -> f32 {
  %c = arith.constant -4.0 : f32
  %r = math.absf %c : f32
  return %r : f32
}

// CHECK-LABEL: @abs_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
// CHECK-NEXT: %[[RES:.*]] = math.absf %[[ARG]] : f32
// CHECK-NEXT: return %[[RES]]
func.func @abs_fold_idempotent(%arg: f32) -> f32 {
  %0 = math.absf %arg : f32
  %1 = math.absf %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @absi_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: i32
// CHECK-NEXT: %[[RES:.*]] = math.absi %[[ARG]] : i32
// CHECK-NEXT: return %[[RES]]
func.func @absi_fold_idempotent(%arg: i32) -> i32 {
  %0 = math.absi %arg : i32
  %1 = math.absi %0 : i32
  return %1 : i32
}

// CHECK-LABEL: @copysign_fold
// CHECK: %[[cst:.+]] = arith.constant -4.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @copysign_fold() -> f32 {
  %c1 = arith.constant 4.0 : f32
  %c2 = arith.constant -9.0 : f32
  %r = math.copysign %c1, %c2 : f32
  return %r : f32
}

// CHECK-LABEL: @copysign_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
func.func @copysign_fold_idempotent(%arg: f32) -> f32 {
  // CHECK-NEXT: return %[[ARG]]
  %0 = math.copysign %arg, %arg : f32
  return %0 : f32
}

// CHECK-LABEL: @ctlz_fold1
// CHECK: %[[cst:.+]] = arith.constant 31 : i32
// CHECK: return %[[cst]]
func.func @ctlz_fold1() -> i32 {
  %c = arith.constant 1 : i32
  %r = math.ctlz %c : i32
  return %r : i32
}

// CHECK-LABEL: @ctlz_fold2
// CHECK: %[[cst:.+]] = arith.constant 7 : i8
// CHECK: return %[[cst]]
func.func @ctlz_fold2() -> i8 {
  %c = arith.constant 1 : i8
  %r = math.ctlz %c : i8
  return %r : i8
}

// CHECK-LABEL: @cttz_fold
// CHECK: %[[cst:.+]] = arith.constant 8 : i32
// CHECK: return %[[cst]]
func.func @cttz_fold() -> i32 {
  %c = arith.constant 256 : i32
  %r = math.cttz %c : i32
  return %r : i32
}

// CHECK-LABEL: @ctpop_fold
// CHECK: %[[cst:.+]] = arith.constant 16 : i32
// CHECK: return %[[cst]]
func.func @ctpop_fold() -> i32 {
  %c = arith.constant 0xFF0000FF : i32
  %r = math.ctpop %c : i32
  return %r : i32
}

// CHECK-LABEL: @log10_fold
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
  // CHECK: return %[[cst]]
func.func @log10_fold() -> f32 {
  %c = arith.constant 100.0 : f32
  %r = math.log10 %c : f32
  return %r : f32
}

// CHECK-LABEL: @log10_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 2.30{{[0-9]+}}e+00]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @log10_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 10.0, 100.0, 200.0]> : vector<4xf32>
  %0 = math.log10 %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @log1p_fold
// CHECK: %[[cst:.+]] = arith.constant 2.8903718 : f32
  // CHECK: return %[[cst]]
func.func @log1p_fold() -> f32 {
  %c = arith.constant 17.0 : f32
  %r = math.log1p %c : f32
  return %r : f32
}

// CHECK-LABEL: @log1p_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[1.38{{[0-9]+}}, 1.79{{[0-9]+}}, 2.07{{[0-9]+}}, 2.48{{[0-9]+}}]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @log1p_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[3.0, 5.0, 7.0, 11.0]> : vector<4xf32>
  %0 = math.log1p %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @log_fold
// CHECK: %[[cst:.+]] = arith.constant 0.693147182 : f32
  // CHECK: return %[[cst]]
func.func @log_fold() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.log %c : f32
  return %r : f32
}

// CHECK-LABEL: @log_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 0.69{{[0-9]+}}, 1.09{{[0-9]+}}, 1.38{{[0-9]+}}]> : vector<4xf32
// CHECK: return %[[cst]]
func.func @log_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %0 = math.log %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @exp_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 7.3890562 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @exp_fold() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.exp %c : f32
  return %r : f32
}

// CHECK-LABEL: @exp_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[2.71{{[0-9]+}}, 7.38{{[0-9]+}}, 20.08{{[0-9]+}}, 54.59{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @exp_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %0 = math.exp %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @exp2_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 4.000000e+00 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @exp2_fold() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.exp2 %c : f32
  return %r : f32
}

// CHECK-LABEL: @exp2_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[2.000000e+00, 4.000000e+00, 8.000000e+00, 1.600000e+01]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @exp2_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %0 = math.exp2 %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @expm1_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 6.3890562 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @expm1_fold() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.expm1 %c : f32
  return %r : f32
}

// CHECK-LABEL: @expm1_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 1.71828{{[0-9]*}}, 0.000000e+00, 1.71828{{[0-9]*}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @expm1_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.expm1 %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}


// CHECK-LABEL: @tan_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 1.55740774 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @tan_fold() -> f32 {
  %c = arith.constant 1.0 : f32
  %r = math.tan %c : f32
  return %r : f32
}

// CHECK-LABEL: @tan_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 1.55{{[0-9]+}}, 0.000000e+00, 1.55{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @tan_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.tan %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @tanh_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 0.76{{[0-9]+}} : f32
// CHECK-NEXT:   return %[[cst]]
func.func @tanh_fold() -> f32 {
  %c = arith.constant 1.0 : f32
  %r = math.tanh %c : f32
  return %r : f32
}

// CHECK-LABEL: @tanh_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 0.76{{[0-9]+}}, 0.000000e+00, 0.76{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @tanh_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.tanh %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @atan_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 0.78{{[0-9]+}} : f32
// CHECK-NEXT:   return %[[cst]]
func.func @atan_fold() -> f32 {
  %c = arith.constant 1.0 : f32
  %r = math.atan %c : f32
  return %r : f32
}

// CHECK-LABEL: @atan_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 0.78{{[0-9]+}}, 0.000000e+00, 0.78{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @atan_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.atan %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @atan2_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @atan2_fold() -> f32 {
  %c1 = arith.constant 0.0 : f32
  %c2 = arith.constant 1.0 : f32
  %r = math.atan2 %c1, %c2 : f32
  return %r : f32
}

// CHECK-LABEL: @atan2_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, 0.000000e+00, 0.46{{[0-9]+}}, 0.46{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @atan2_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 0.0, 1.0, 1.0]> : vector<4xf32>
  %v2 = arith.constant dense<[1.0, 1.0, 2.0, 2.0]> : vector<4xf32>
  %0 = math.atan2 %v1, %v2 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @atan2_fold_signed_zero
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, -0.000000e+00, 3.14{{[0-9]+}}, -3.14{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @atan2_fold_signed_zero() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, -0.0, 0.0, -0.0]> : vector<4xf32>
  %v2 = arith.constant dense<[0.0, 0.0, -0.0, -0.0]> : vector<4xf32>
  %0 = math.atan2 %v1, %v2 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @cos_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 0.54{{[0-9]+}} : f32
// CHECK-NEXT:   return %[[cst]]
func.func @cos_fold() -> f32 {
  %c = arith.constant 1.0 : f32
  %r = math.cos %c : f32
  return %r : f32
}

// CHECK-LABEL: @cos_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[1.000000e+00, 0.54{{[0-9]+}}, 1.000000e+00, 0.54{{[0-9]+}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @cos_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.cos %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @roundeven_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @roundeven_fold() -> f32 {
  %c = arith.constant 1.5 : f32
  %r = math.roundeven %c : f32
  return %r : f32
}

// CHECK-LABEL: @roundeven_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
// CHECK-NEXT: %[[RES:.*]] = math.roundeven %[[ARG]] : f32
// CHECK-NEXT: return %[[RES]]
func.func @roundeven_fold_idempotent(%arg: f32) -> f32 {
  %0 = math.roundeven %arg : f32
  %1 = math.roundeven %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @roundeven_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, -0.000000e+00, 2.000000e+00, -2.000000e+00]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @roundeven_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.5, -0.5, 1.5, -1.5]> : vector<4xf32>
  %0 = math.roundeven %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @round_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @round_fold() -> f32 {
  %c = arith.constant 1.5 : f32
  %r = math.round %c : f32
  return %r : f32
}

// CHECK-LABEL: @round_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
// CHECK-NEXT: %[[RES:.*]] = math.round %[[ARG]] : f32
// CHECK-NEXT: return %[[RES]]
func.func @round_fold_idempotent(%arg: f32) -> f32 {
  %0 = math.round %arg : f32
  %1 = math.round %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @round_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[1.000000e+00, -1.000000e+00, 2.000000e+00, -2.000000e+00]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @round_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.5, -0.5, 1.5, -1.5]> : vector<4xf32>
  %0 = math.round %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @floor_fold
// CHECK: %[[cst:.+]] = arith.constant 0.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @floor_fold() -> f32 {
  %c = arith.constant 0.3 : f32
  %r = math.floor %c : f32
  return %r : f32
}

// CHECK-LABEL: @floor_fold2
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f32
// CHECK: return %[[cst]]
func.func @floor_fold2() -> f32 {
  %c = arith.constant 2.0 : f32
  %r = math.floor %c : f32
  return %r : f32
}

// CHECK-LABEL: @floor_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
// CHECK-NEXT: %[[RES:.*]] = math.floor %[[ARG]] : f32
// CHECK-NEXT: return %[[RES]]
func.func @floor_fold_idempotent(%arg: f32) -> f32 {
  %0 = math.floor %arg : f32
  %1 = math.floor %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @trunc_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:   return %[[cst]]
func.func @trunc_fold() -> f32 {
  %c = arith.constant 1.1 : f32
  %r = math.trunc %c : f32
  return %r : f32
}

// CHECK-LABEL: @trunc_fold_idempotent
// CHECK-SAME: %[[ARG:.*]]: f32
func.func @trunc_fold_idempotent(%arg: f32) -> f32 {
  // CHECK-NEXT: %[[RES:.*]] = math.trunc %[[ARG]] : f32
  // CHECK-NEXT: return %[[RES]]
  %0 = math.trunc %arg : f32
  %1 = math.trunc %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @trunc_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, -0.000000e+00, 1.000000e+00, -1.000000e+00]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @trunc_fold_vec() -> (vector<4xf32>) {
  %v = arith.constant dense<[0.5, -0.5, 1.5, -1.5]> : vector<4xf32>
  %0 = math.trunc %v : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @sin_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant {{0.84[0-9]+|8.4[0-9]+e-01}} : f32
// CHECK-NEXT:   return %[[cst]]
func.func @sin_fold() -> f32 {
  %c = arith.constant 1.0 : f32
  %r = math.sin %c : f32
  return %r : f32
}

// CHECK-LABEL: @sin_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, {{0.84[0-9]+|8.4[0-9]+e-01}}, 0.000000e+00, {{0.84[0-9]+|8.4[0-9]+e-01}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @sin_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.sin %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @erf_fold
// CHECK-NEXT: %[[cst:.+]] = arith.constant {{0.84[0-9]+|8.4[0-9]+e-01}} : f32
// CHECK-NEXT:   return %[[cst]]
func.func @erf_fold() -> f32 {
  %c = arith.constant 1.0 : f32
  %r = math.erf %c : f32
  return %r : f32
}

// CHECK-LABEL: @erf_fold_vec
// CHECK-NEXT: %[[cst:.+]] = arith.constant dense<[0.000000e+00, {{0.84[0-9]+|8.4[0-9]+e-01}}, 0.000000e+00, {{0.84[0-9]+|8.4[0-9]+e-01}}]> : vector<4xf32>
// CHECK-NEXT:   return %[[cst]]
func.func @erf_fold_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %0 = math.erf %v1 : vector<4xf32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @abs_poison
//       CHECK:   %[[P:.*]] = ub.poison : f32
//       CHECK:   return %[[P]]
func.func @abs_poison() -> f32 {
  %0 = ub.poison : f32
  %1 = math.absf %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @isfinite_fold
// CHECK: %[[cst:.+]] = arith.constant true
// CHECK: return %[[cst]]
func.func @isfinite_fold() -> i1 {
  %c = arith.constant 2.0 : f32
  %r = math.isfinite %c : f32
  return %r : i1
}

// CHECK-LABEL: @isfinite_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<true> : vector<4xi1>
// CHECK: return %[[cst]]
func.func @isfinite_fold_vec() -> (vector<4xi1>) {
  %v1 = arith.constant dense<2.0> : vector<4xf32>
  %0 = math.isfinite %v1 : vector<4xf32>
  return %0 : vector<4xi1>
}

// CHECK-LABEL: @isinf_fold
// CHECK: %[[cst:.+]] = arith.constant false
// CHECK: return %[[cst]]
func.func @isinf_fold() -> i1 {
  %c = arith.constant 2.0 : f32
  %r = math.isinf %c : f32
  return %r : i1
}

// CHECK-LABEL: @isinf_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<false> : vector<4xi1>
// CHECK: return %[[cst]]
func.func @isinf_fold_vec() -> (vector<4xi1>) {
  %v1 = arith.constant dense<2.0> : vector<4xf32>
  %0 = math.isinf %v1 : vector<4xf32>
  return %0 : vector<4xi1>
}

// CHECK-LABEL: @isnan_fold
// CHECK: %[[cst:.+]] = arith.constant false
// CHECK: return %[[cst]]
func.func @isnan_fold() -> i1 {
  %c = arith.constant 2.0 : f32
  %r = math.isnan %c : f32
  return %r : i1
}

// CHECK-LABEL: @isnan_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<false> : vector<4xi1>
// CHECK: return %[[cst]]
func.func @isnan_fold_vec() -> (vector<4xi1>) {
  %v1 = arith.constant dense<2.0> : vector<4xf32>
  %0 = math.isnan %v1 : vector<4xf32>
  return %0 : vector<4xi1>
}

// CHECK-LABEL: @isnormal_fold
// CHECK: %[[cst:.+]] = arith.constant true
// CHECK: return %[[cst]]
func.func @isnormal_fold() -> i1 {
  %c = arith.constant 2.0 : f32
  %r = math.isnormal %c : f32
  return %r : i1
}

// CHECK-LABEL: @isnormal_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<true> : vector<4xi1>
// CHECK: return %[[cst]]
func.func @isnormal_fold_vec() -> (vector<4xi1>) {
  %v1 = arith.constant dense<2.0> : vector<4xf32>
  %0 = math.isnormal %v1 : vector<4xf32>
  return %0 : vector<4xi1>
}

// CHECK-LABEL: func.func @ipowi_i1_const_pos_exp
// CHECK: %[[T:.+]] = arith.constant true
// CHECK: %[[F:.+]] = arith.constant false
// CHECK: %[[R:.+]] = math.ipowi %[[T]], %[[F]] : i1
// CHECK: return %[[R]] : i1
func.func @ipowi_i1_const_pos_exp() -> i1 {
  %b = arith.constant true    
  %e = arith.constant false   
  %r = math.ipowi %b, %e : i1
  return %r : i1
}

// CHECK-LABEL: func.func @ipowi_i1_const_neg_exp
// CHECK: %[[T:.+]] = arith.constant true
// CHECK: %[[R:.+]] = math.ipowi %[[T]], %[[T]] : i1
// CHECK: return %[[R]] : i1
func.func @ipowi_i1_const_neg_exp() -> i1 {
  %b = arith.constant true    
  %e = arith.constant true    
  %r = math.ipowi %b, %e : i1
  return %r : i1
}

// CHECK-LABEL: @fpowi_fold
// CHECK: %[[cst:.+]] = arith.constant 4.000000e+00 : f64
// CHECK: %[[cst0:.+]] = arith.constant 4.000000e+00 : f32
// CHECK: return %[[cst]], %[[cst0]] : f64, f32
func.func @fpowi_fold() -> (f64, f32) {
  %cst = arith.constant 2.000000e+00 : f64
  %cst_0 = arith.constant 2.000000e+00 : f32
  %c2_i32 = arith.constant 2 : i32
  %0 = math.fpowi %cst, %c2_i32 : f64, i32
  %1 = math.fpowi %cst_0, %c2_i32 : f32, i32
  return %0, %1 : f64, f32
}

// CHECK-LABEL: @fpowi_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[1.000000e+00, 1.600000e+01, 9.000000e+00, 1.600000e+01]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @fpowi_fold_vec() -> vector<4xf32> {
  %cst = arith.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]> : vector<4xf32>
  %cst_0 = arith.constant dense<[2, 4, 2, 2]> : vector<4xi32>
  %0 = math.fpowi %cst, %cst_0 : vector<4xf32>, vector<4xi32>
  return %0 : vector<4xf32>
}

// CHECK-LABEL: @fpowi_fold_const
// CHECK: %[[cst:.+]] = arith.constant 29.1229134 : f32
// CHECK: return %[[cst]]
func.func @fpowi_fold_const() -> f32 {
  %cst = arith.constant 1.234567 : f32
  %c16_i32 = arith.constant 16 : i32
  %0 = math.fpowi %cst, %c16_i32 : f32, i32
  return %0 : f32
}

// The fold no longer requires the exponent to be exactly representable as
// f32: it is used as an integer, so this folds and overflows to +inf.
// CHECK-LABEL: @fpowi_fold_overflow
// CHECK: %[[cst:.+]] = arith.constant 0x7F800000 : f32
// CHECK: return %[[cst]]
func.func @fpowi_fold_overflow() -> f32 {
  %cst = arith.constant 2.000000e+00 : f32
  %c16777217_i32 = arith.constant 16777217 : i32
  %0 = math.fpowi %cst, %c16777217_i32 : f32, i32
  return %0 : f32
}

// CHECK-LABEL: @sincos_fold_f32
// CHECK: %[[sin:.+]] = arith.constant 0.84{{[0-9]+}} : f32
// CHECK: %[[cos:.+]] = arith.constant 0.54{{[0-9]+}} : f32
// CHECK: return %[[sin]], %[[cos]]
func.func @sincos_fold_f32() -> (f32, f32) {
  %cst = arith.constant 1.000000e+00 : f32
  %sin, %cos = math.sincos %cst : f32
  return %sin, %cos : f32, f32
}

// CHECK-LABEL: @sincos_fold_f64
// CHECK: %[[sin:.+]] = arith.constant 0.84{{[0-9]+}} : f64
// CHECK: %[[cos:.+]] = arith.constant 0.54{{[0-9]+}} : f64
// CHECK: return %[[sin]], %[[cos]]
func.func @sincos_fold_f64() -> (f64, f64) {
  %cst = arith.constant 1.000000e+00 : f64
  %sin, %cos = math.sincos %cst : f64
  return %sin, %cos : f64, f64
}

// CHECK-LABEL: @sincos_fold_vec
// CHECK: %[[sin:.+]] = arith.constant dense<[0.000000e+00, 0.84{{[0-9]+}}, 0.000000e+00, 0.84{{[0-9]+}}]> : vector<4xf32>
// CHECK: %[[cos:.+]] = arith.constant dense<[1.000000e+00, 0.54{{[0-9]+}}, 1.000000e+00, 0.54{{[0-9]+}}]> : vector<4xf32>
// CHECK: return %[[sin]], %[[cos]]
func.func @sincos_fold_vec() -> (vector<4xf32>, vector<4xf32>) {
  %cst = arith.constant dense<[0.0, 1.0, 0.0, 1.0]> : vector<4xf32>
  %sin, %cos = math.sincos %cst : vector<4xf32>
  return %sin, %cos : vector<4xf32>, vector<4xf32>
}

// CHECK-LABEL: @cbrt_fold
// CHECK: %[[cst:.+]] = arith.constant 2.000000e+00 : f64
// CHECK: %[[cst0:.+]] = arith.constant -2.000000e+00 : f32
// CHECK: return %[[cst]], %[[cst0]]
func.func @cbrt_fold() -> (f64, f32) {
  %cst = arith.constant 8.000000e+00 : f64
  %cst_0 = arith.constant -8.000000e+00 : f32
  %0 = math.cbrt %cst : f64
  %1 = math.cbrt %cst_0 : f32
  return %0, %1 : f64, f32
}

// CHECK-LABEL: @cbrt_fold_vec
// CHECK: %[[cst:.+]] = arith.constant dense<[-1.000000e+00, 0.000000e+00, 1.000000e+00, 2.000000e+00]> : vector<4xf32>
// CHECK: return %[[cst]]
func.func @cbrt_fold_vec() -> vector<4xf32> {
  %cst = arith.constant dense<[-1.0, 0.0, 1.0, 8.0]> : vector<4xf32>
  %0 = math.cbrt %cst : vector<4xf32>
  return %0 : vector<4xf32>
}
