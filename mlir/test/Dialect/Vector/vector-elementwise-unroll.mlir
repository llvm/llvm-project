// RUN: mlir-opt %s -test-vector-unrolling-patterns -split-input-file | FileCheck %s

func.func @vector_fma(%a: vector<4x4xf32>, %b: vector<4x4xf32>, %c: vector<4x4xf32>) -> vector<4x4xf32> {
  %0 = vector.fma %a, %b, %c: vector<4x4xf32>
  return %0 : vector<4x4xf32>
}
//   CHECK-LABEL: func @vector_fma
// CHECK-COUNT-4: vector.fma %{{.+}}, %{{.+}}, %{{.+}} : vector<2x2xf32>

// -----

// TargetShape is [2x2]
func.func @vector_fma_scalable(%a: vector<4x[2]xf32>) -> vector<4x[2]xf32> {
  %0 = vector.fma %a, %a, %a : vector<4x[2]xf32>
  return %0 : vector<4x[2]xf32>
}
//   CHECK-LABEL: func @vector_fma_scalable
// CHECK-COUNT-2: vector.fma %{{.+}}, %{{.+}}, %{{.+}} : vector<2x[2]xf32>

// -----

// TargetShape is [2x2]
// Not supported: the target shape would split the scalable dim.
func.func @negative_vector_fma_scalable_split(%a: vector<4x[4]xf32>) -> vector<4x[4]xf32> {
  %0 = vector.fma %a, %a, %a : vector<4x[4]xf32>
  return %0 : vector<4x[4]xf32>
}
// CHECK-LABEL: func @negative_vector_fma_scalable_split
//  CHECK-SAME: (%[[A:.*]]: vector<4x[4]xf32>)
//       CHECK:   %[[FMA:.*]] = vector.fma %[[A]], %[[A]], %[[A]] : vector<4x[4]xf32>
//       CHECK:   return %[[FMA]]

// -----

// TargetShape is [2x2]
// Not supported: only a scalable trailing dim is.
func.func @negative_vector_fma_scalable_leading(%a: vector<[2]x4xf32>) -> vector<[2]x4xf32> {
  %0 = vector.fma %a, %a, %a : vector<[2]x4xf32>
  return %0 : vector<[2]x4xf32>
}
// CHECK-LABEL: func @negative_vector_fma_scalable_leading
//  CHECK-SAME: (%[[A:.*]]: vector<[2]x4xf32>)
//       CHECK:   %[[FMA:.*]] = vector.fma %[[A]], %[[A]], %[[A]] : vector<[2]x4xf32>
//       CHECK:   return %[[FMA]]

// -----

func.func @vector_fma_3d(%a: vector<3x2x2xf32>) -> vector<3x2x2xf32>{
  %0 = vector.fma %a, %a, %a : vector<3x2x2xf32>
  return %0 : vector<3x2x2xf32>
}
// CHECK-LABEL: func @vector_fma_3d
//  CHECK-SAME:   (%[[SRC:.*]]: vector<3x2x2xf32>) -> vector<3x2x2xf32> {
//       CHECK:   %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<3x2x2xf32>
//       CHECK:   %[[E_LHS_0:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_LHS_0:.*]] = vector.shape_cast %[[E_LHS_0]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_RHS_0:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_RHS_0:.*]] = vector.shape_cast %[[E_RHS_0]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_OUT_0:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_OUT_0:.*]] = vector.shape_cast %[[E_OUT_0]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[FMA0:.*]] = vector.fma %[[S_LHS_0]], %[[S_RHS_0]], %[[S_OUT_0]] : vector<2x2xf32>
//       CHECK:   %[[I0:.*]] = vector.insert_strided_slice %[[FMA0]], %[[CST]] offsets = [0, 0, 0], strides = [1, 1] : vector<2x2xf32> into vector<3x2x2xf32>
//       CHECK:   %[[E_LHS_1:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_LHS_1:.*]] = vector.shape_cast %[[E_LHS_1]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_RHS_1:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_RHS_1:.*]] = vector.shape_cast %[[E_RHS_1]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_OUT_1:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_OUT_1:.*]] = vector.shape_cast %[[E_OUT_1]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[FMA1:.*]] = vector.fma %[[S_LHS_1]], %[[S_RHS_1]], %[[S_OUT_1]] : vector<2x2xf32>
//       CHECK:   %[[I1:.*]] = vector.insert_strided_slice %[[FMA1]], %[[I0]] offsets = [1, 0, 0], strides = [1, 1] : vector<2x2xf32> into vector<3x2x2xf32>
//       CHECK:   %[[E_LHS_2:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [2, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_LHS_2:.*]] = vector.shape_cast %[[E_LHS_2]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_RHS_2:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [2, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_RHS_2:.*]] = vector.shape_cast %[[E_RHS_2]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_OUT_2:.*]] = vector.extract_strided_slice %[[SRC]] offsets = [2, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<3x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_OUT_2:.*]] = vector.shape_cast %[[E_OUT_2]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[FMA2:.*]] = vector.fma %[[S_LHS_2]], %[[S_RHS_2]], %[[S_OUT_2]] : vector<2x2xf32>
//       CHECK:   %[[I2:.*]] = vector.insert_strided_slice %[[FMA2]], %[[I1]] offsets = [2, 0, 0], strides = [1, 1] : vector<2x2xf32> into vector<3x2x2xf32>
//       CHECK:   return %[[I2]] : vector<3x2x2xf32>

// -----

func.func @elementwise_3D_to_2D(%v1: vector<2x2x2xf32>, %v2: vector<2x2x2xf32>) -> vector<2x2x2xf32> {
  %0 = arith.addf %v1, %v2 fastmath<nnan> {test.marker} : vector<2x2x2xf32>
  return %0 : vector<2x2x2xf32>
}
// CHECK-LABEL: func @elementwise_3D_to_2D
//  CHECK-SAME: (%[[ARG0:.*]]: vector<2x2x2xf32>, %[[ARG1:.*]]: vector<2x2x2xf32>) -> vector<2x2x2xf32> {
//       CHECK:   %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<2x2x2xf32>
//       CHECK:   %[[E_LHS_0:.*]] = vector.extract_strided_slice %[[ARG0]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_LHS_0:.*]] = vector.shape_cast %[[E_LHS_0]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_RHS_0:.*]] = vector.extract_strided_slice %[[ARG1]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_RHS_0:.*]] = vector.shape_cast %[[E_RHS_0]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[ADD0:.*]] = arith.addf %[[S_LHS_0]], %[[S_RHS_0]] fastmath<nnan> {test.marker} : vector<2x2xf32>
//       CHECK:   %[[I0:.*]] = vector.insert_strided_slice %[[ADD0]], %[[CST]] offsets = [0, 0, 0], strides = [1, 1] : vector<2x2xf32> into vector<2x2x2xf32>
//       CHECK:   %[[E_LHS_1:.*]] = vector.extract_strided_slice %[[ARG0]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_LHS_1:.*]] = vector.shape_cast %[[E_LHS_1]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[E_RHS_1:.*]] = vector.extract_strided_slice %[[ARG1]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x2xf32> to vector<1x2x2xf32>
//       CHECK:   %[[S_RHS_1:.*]] = vector.shape_cast %[[E_RHS_1]] : vector<1x2x2xf32> to vector<2x2xf32>
//       CHECK:   %[[ADD1:.*]] = arith.addf %[[S_LHS_1]], %[[S_RHS_1]] fastmath<nnan> {test.marker} : vector<2x2xf32>
//       CHECK:   %[[I1:.*]] = vector.insert_strided_slice %[[ADD1]], %[[I0]] offsets = [1, 0, 0], strides = [1, 1] : vector<2x2xf32> into vector<2x2x2xf32>
//       CHECK:   return %[[I1]] : vector<2x2x2xf32>

// -----

// TargetShape is [2x2]
func.func @elementwise_3D_to_2D_scalable(%v1: vector<2x2x[2]xf32>, %v2: vector<2x2x[2]xf32>) -> vector<2x2x[2]xf32> {
  %0 = arith.addf %v1, %v2 : vector<2x2x[2]xf32>
  return %0 : vector<2x2x[2]xf32>
}
// CHECK-LABEL: func @elementwise_3D_to_2D_scalable
//  CHECK-SAME: (%[[ARG0:.*]]: vector<2x2x[2]xf32>, %[[ARG1:.*]]: vector<2x2x[2]xf32>) -> vector<2x2x[2]xf32> {
//       CHECK:   %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<2x2x[2]xf32>
//       CHECK:   %[[E_LHS_0:.*]] = vector.extract_strided_slice %[[ARG0]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x[2]xf32> to vector<1x2x[2]xf32>
//       CHECK:   %[[S_LHS_0:.*]] = vector.shape_cast %[[E_LHS_0]] : vector<1x2x[2]xf32> to vector<2x[2]xf32>
//       CHECK:   %[[E_RHS_0:.*]] = vector.extract_strided_slice %[[ARG1]] offsets = [0, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x[2]xf32> to vector<1x2x[2]xf32>
//       CHECK:   %[[S_RHS_0:.*]] = vector.shape_cast %[[E_RHS_0]] : vector<1x2x[2]xf32> to vector<2x[2]xf32>
//       CHECK:   %[[ADD0:.*]] = arith.addf %[[S_LHS_0]], %[[S_RHS_0]] : vector<2x[2]xf32>
//       CHECK:   %[[I0:.*]] = vector.insert_strided_slice %[[ADD0]], %[[CST]] offsets = [0, 0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<2x2x[2]xf32>
//       CHECK:   %[[E_LHS_1:.*]] = vector.extract_strided_slice %[[ARG0]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x[2]xf32> to vector<1x2x[2]xf32>
//       CHECK:   %[[S_LHS_1:.*]] = vector.shape_cast %[[E_LHS_1]] : vector<1x2x[2]xf32> to vector<2x[2]xf32>
//       CHECK:   %[[E_RHS_1:.*]] = vector.extract_strided_slice %[[ARG1]] offsets = [1, 0, 0], sizes = [1, 2, 2], strides = [1, 1, 1] : vector<2x2x[2]xf32> to vector<1x2x[2]xf32>
//       CHECK:   %[[S_RHS_1:.*]] = vector.shape_cast %[[E_RHS_1]] : vector<1x2x[2]xf32> to vector<2x[2]xf32>
//       CHECK:   %[[ADD1:.*]] = arith.addf %[[S_LHS_1]], %[[S_RHS_1]] : vector<2x[2]xf32>
//       CHECK:   %[[I1:.*]] = vector.insert_strided_slice %[[ADD1]], %[[I0]] offsets = [1, 0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<2x2x[2]xf32>
//       CHECK:   return %[[I1]] : vector<2x2x[2]xf32>

// -----

func.func @elementwise_4D_to_2D(%v1: vector<2x2x2x2xf32>, %v2: vector<2x2x2x2xf32>) -> vector<2x2x2x2xf32> {
  %0 = arith.addf %v1, %v2 : vector<2x2x2x2xf32>
  return %0 : vector<2x2x2x2xf32>
}

// CHECK-LABEL: func @elementwise_4D_to_2D
// CHECK-COUNT-4:   arith.addf %{{.*}}, %{{.*}} : vector<2x2xf32>
// CHECK-NOT: arith.addf
// CHECK: return
