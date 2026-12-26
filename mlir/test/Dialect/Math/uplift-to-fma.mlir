// RUN: mlir-opt %s --split-input-file --math-uplift-to-fma | FileCheck %s

// CHECK-LABEL: func @no_fma_without_fastmath
//  CHECK-SAME: (%[[ARG1:.*]]: f32, %[[ARG2:.*]]: f32, %[[ARG3:.*]]: f32)
//       CHECK: %[[V1:.*]] = arith.mulf %[[ARG1]], %[[ARG2]]
//       CHECK: %[[V2:.*]] = arith.addf %[[V1]], %[[ARG3]]
//       CHECK: return %[[V2]]
func.func @no_fma_without_fastmath(%arg1: f32, %arg2: f32, %arg3: f32) -> f32 {
  %1 = arith.mulf %arg1, %arg2 : f32
  %2 = arith.addf %1, %arg3 : f32
  return %2 : f32
}

// -----

// CHECK-LABEL: func @fma_preserves_all_fastmath_flags
//  CHECK-SAME: (%[[ARG1:.*]]: f32, %[[ARG2:.*]]: f32, %[[ARG3:.*]]: f32)
//       CHECK: %[[RES:.*]] = math.fma %[[ARG1]], %[[ARG2]], %[[ARG3]] fastmath<fast> : f32
//       CHECK: return %[[RES]]
func.func @fma_preserves_all_fastmath_flags(
    %arg1: f32, %arg2: f32, %arg3: f32) -> f32 {
  %1 = arith.mulf %arg1, %arg2 fastmath<fast> : f32
  %2 = arith.addf %1, %arg3 fastmath<fast> : f32
  return %2 : f32
}

// -----

// CHECK-LABEL: func @fma_intersects_fastmath_flags
//  CHECK-SAME: (%[[ARG1:.*]]: f32, %[[ARG2:.*]]: f32, %[[ARG3:.*]]: f32)
//       CHECK: %[[RES:.*]] = math.fma %[[ARG1]], %[[ARG2]], %[[ARG3]] fastmath<contract> : f32
//       CHECK: return %[[RES]]
func.func @fma_intersects_fastmath_flags(
    %arg1: f32, %arg2: f32, %arg3: f32) -> f32 {
  %1 = arith.mulf %arg1, %arg2 fastmath<fast> : f32
  %2 = arith.addf %arg3, %1 fastmath<contract> : f32
  return %2 : f32
}

// -----

// CHECK-LABEL: func @fma_uses_add_rounding_mode
//  CHECK-SAME: (%[[A:.*]]: f32, %[[B:.*]]: f32, %[[C:.*]]: f32)
//       CHECK: %[[FMA:.*]] = math.fma %[[A]], %[[B]], %[[C]] downward fastmath<contract> : f32
//       CHECK: return %[[FMA]]
func.func @fma_uses_add_rounding_mode(%a: f32, %b: f32, %c: f32) -> f32 {
  %p = arith.mulf %a, %b upward fastmath<contract> : f32
  %r = arith.addf %p, %c downward fastmath<contract> : f32
  return %r : f32
}
