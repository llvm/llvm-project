// RUN: mlir-opt %s -test-vector-unrolling-patterns -split-input-file | FileCheck %s

func.func @vector_load_2D(%mem: memref<4x4xf16>) -> vector<4x4xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] : memref<4x4xf16>, vector<4x4xf16>
  return %0 : vector<4x4xf16>
}

// CHECK-LABEL: func.func @vector_load_2D(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x4xf16>) -> vector<4x4xf16> {
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<4x4xf16>
  // CHECK: %[[V0:.*]] = vector.load %[[ARG]][%[[C0]], %[[C0]]] : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: %[[V1:.*]] = vector.insert_strided_slice %[[V0]], %[[CST]] offsets = [0, 0], strides = [1, 1] : vector<2x2xf16> into vector<4x4xf16>
  // CHECK: %[[V2:.*]] = vector.load %[[ARG]][%[[C0]], %[[C2]]] : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: %[[V3:.*]] = vector.insert_strided_slice %[[V2]], %[[V1]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf16> into vector<4x4xf16>
  // CHECK: %[[V4:.*]] = vector.load %[[ARG]][%[[C2]], %[[C0]]] : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: %[[V5:.*]] = vector.insert_strided_slice %[[V4]], %[[V3]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf16> into vector<4x4xf16>
  // CHECK: %[[V6:.*]] = vector.load %[[ARG]][%[[C2]], %[[C2]]] : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: %[[V7:.*]] = vector.insert_strided_slice %[[V6]], %[[V5]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf16> into vector<4x4xf16>
  // CHECK: return %[[V7]] : vector<4x4xf16>

// -----

// TargetShape is [2x2]
func.func @vector_load_2D_scalable(%mem: memref<4x?xf16>) -> vector<4x[2]xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] : memref<4x?xf16>, vector<4x[2]xf16>
  return %0 : vector<4x[2]xf16>
}

// CHECK-LABEL: func.func @vector_load_2D_scalable(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x?xf16>) -> vector<4x[2]xf16> {
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<4x[2]xf16>
  // CHECK: %[[V0:.*]] = vector.load %[[ARG]][%[[C0]], %[[C0]]] : memref<4x?xf16>, vector<2x[2]xf16>
  // CHECK: %[[V1:.*]] = vector.insert_strided_slice %[[V0]], %[[CST]] offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf16> into vector<4x[2]xf16>
  // CHECK: %[[V2:.*]] = vector.load %[[ARG]][%[[C2]], %[[C0]]] : memref<4x?xf16>, vector<2x[2]xf16>
  // CHECK: %[[V3:.*]] = vector.insert_strided_slice %[[V2]], %[[V1]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf16> into vector<4x[2]xf16>
  // CHECK: return %[[V3]] : vector<4x[2]xf16>

// -----

// TargetShape is [2x2], which has a lower rank than the vector.
func.func @vector_load_3D_scalable(%mem: memref<4x4x?xf16>) -> vector<2x4x[2]xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0, %c0] : memref<4x4x?xf16>, vector<2x4x[2]xf16>
  return %0 : vector<2x4x[2]xf16>
}

// CHECK-LABEL: func.func @vector_load_3D_scalable(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x4x?xf16>) -> vector<2x4x[2]xf16> {
  // CHECK: %[[C1:.*]] = arith.constant 1 : index
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<2x4x[2]xf16>
  // CHECK: %[[V0:.*]] = vector.load %[[ARG]][%[[C0]], %[[C0]], %[[C0]]] : memref<4x4x?xf16>, vector<2x[2]xf16>
  // CHECK: %[[V1:.*]] = vector.insert_strided_slice %[[V0]], %[[CST]] offsets = [0, 0, 0], strides = [1, 1] : vector<2x[2]xf16> into vector<2x4x[2]xf16>
  // CHECK: %[[V2:.*]] = vector.load %[[ARG]][%[[C0]], %[[C2]], %[[C0]]] : memref<4x4x?xf16>, vector<2x[2]xf16>
  // CHECK: %[[V3:.*]] = vector.insert_strided_slice %[[V2]], %[[V1]] offsets = [0, 2, 0], strides = [1, 1] : vector<2x[2]xf16> into vector<2x4x[2]xf16>
  // CHECK: %[[V4:.*]] = vector.load %[[ARG]][%[[C1]], %[[C0]], %[[C0]]] : memref<4x4x?xf16>, vector<2x[2]xf16>
  // CHECK: %[[V5:.*]] = vector.insert_strided_slice %[[V4]], %[[V3]] offsets = [1, 0, 0], strides = [1, 1] : vector<2x[2]xf16> into vector<2x4x[2]xf16>
  // CHECK: %[[V6:.*]] = vector.load %[[ARG]][%[[C1]], %[[C2]], %[[C0]]] : memref<4x4x?xf16>, vector<2x[2]xf16>
  // CHECK: %[[V7:.*]] = vector.insert_strided_slice %[[V6]], %[[V5]] offsets = [1, 2, 0], strides = [1, 1] : vector<2x[2]xf16> into vector<2x4x[2]xf16>
  // CHECK: return %[[V7]] : vector<2x4x[2]xf16>

// -----

// TargetShape is [2x2]
// Not supported: the target shape would split the scalable dim.
func.func @negative_vector_load_2D_scalable_split(%mem: memref<4x?xf16>) -> vector<4x[4]xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] : memref<4x?xf16>, vector<4x[4]xf16>
  return %0 : vector<4x[4]xf16>
}

// CHECK-LABEL: func.func @negative_vector_load_2D_scalable_split(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x?xf16>) -> vector<4x[4]xf16> {
  // CHECK: %[[V:.*]] = vector.load %[[ARG]]{{.*}} : memref<4x?xf16>, vector<4x[4]xf16>
  // CHECK: return %[[V]] : vector<4x[4]xf16>

// -----

// TargetShape is [2x2]
// Not supported: only a scalable trailing dim is.
func.func @negative_vector_load_2D_scalable_leading(%mem: memref<?x4xf16>) -> vector<[2]x4xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] : memref<?x4xf16>, vector<[2]x4xf16>
  return %0 : vector<[2]x4xf16>
}

// CHECK-LABEL: func.func @negative_vector_load_2D_scalable_leading(
// CHECK-SAME:  %[[ARG:.*]]: memref<?x4xf16>) -> vector<[2]x4xf16> {
  // CHECK: %[[V:.*]] = vector.load %[[ARG]]{{.*}} : memref<?x4xf16>, vector<[2]x4xf16>
  // CHECK: return %[[V]] : vector<[2]x4xf16>

// -----

// The tiles at offsets [0, 2] and [2, 2] are 4 bytes past a 16-byte boundary.
func.func @vector_load_2D_alignment(%mem: memref<4x4xf16>) -> vector<4x4xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] alignment = 16 nontemporal = true : memref<4x4xf16>, vector<4x4xf16>
  return %0 : vector<4x4xf16>
}

// CHECK-LABEL: func.func @vector_load_2D_alignment(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x4xf16>) -> vector<4x4xf16> {
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: vector.load %[[ARG]][%[[C0]], %[[C0]]] alignment = 16 nontemporal = true : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C0]], %[[C2]]] alignment = 4 nontemporal = true : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C2]], %[[C0]]] alignment = 16 nontemporal = true : memref<4x4xf16>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C2]], %[[C2]]] alignment = 4 nontemporal = true : memref<4x4xf16>, vector<2x2xf16>

// -----

// A tile at a non-zero offset along a dynamic stride has no known alignment.
func.func @vector_load_2D_alignment_dynamic_stride(%mem: memref<4x4xf16, strided<[?, 1]>>) -> vector<4x4xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] alignment = 16 : memref<4x4xf16, strided<[?, 1]>>, vector<4x4xf16>
  return %0 : vector<4x4xf16>
}

// CHECK-LABEL: func.func @vector_load_2D_alignment_dynamic_stride(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x4xf16, strided<[?, 1]>>) -> vector<4x4xf16> {
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: vector.load %[[ARG]][%[[C0]], %[[C0]]] alignment = 16 : memref<4x4xf16, strided<[?, 1]>>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C0]], %[[C2]]] alignment = 4 : memref<4x4xf16, strided<[?, 1]>>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C2]], %[[C0]]] : memref<4x4xf16, strided<[?, 1]>>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C2]], %[[C2]]] : memref<4x4xf16, strided<[?, 1]>>, vector<2x2xf16>

// -----

// The byte offset of the tiles at [2, 0] and [2, 2] does not fit in 64 bits.
func.func @vector_load_2D_alignment_overflow(%mem: memref<4x4xf16, strided<[4611686018427387904, 1]>>) -> vector<4x4xf16> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %mem[%c0, %c0] alignment = 16 : memref<4x4xf16, strided<[4611686018427387904, 1]>>, vector<4x4xf16>
  return %0 : vector<4x4xf16>
}

// CHECK-LABEL: func.func @vector_load_2D_alignment_overflow(
// CHECK-SAME:  %[[ARG:.*]]: memref<4x4xf16, strided<[4611686018427387904, 1]>>) -> vector<4x4xf16> {
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: vector.load %[[ARG]][%[[C0]], %[[C0]]] alignment = 16 : memref<4x4xf16, strided<[4611686018427387904, 1]>>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C0]], %[[C2]]] alignment = 4 : memref<4x4xf16, strided<[4611686018427387904, 1]>>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C2]], %[[C0]]] : memref<4x4xf16, strided<[4611686018427387904, 1]>>, vector<2x2xf16>
  // CHECK: vector.load %[[ARG]][%[[C2]], %[[C2]]] : memref<4x4xf16, strided<[4611686018427387904, 1]>>, vector<2x2xf16>
