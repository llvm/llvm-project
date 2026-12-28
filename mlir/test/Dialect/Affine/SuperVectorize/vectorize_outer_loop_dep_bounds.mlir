// RUN: mlir-opt %s -affine-super-vectorize="virtual-vector-size=4" | FileCheck %s
// RUN: mlir-opt %s -affine-super-vectorize="virtual-vector-size=4,4" | FileCheck %s --check-prefix=VEC2D

#id = affine_map<(d0) -> (d0)>
#reverse = affine_map<(d0) -> (4 - d0)>

// Vectorizing the outer loop would give all lanes the trip count of lane
// zero, producing [4, 4, 4, 4] instead of [4, 3, 2, 1].
// CHECK-LABEL: func.func @varying_upper_bound(
// CHECK: affine.for %{{.*}} = 0 to 4 {
// CHECK: affine.store
func.func @varying_upper_bound(%out: memref<4xi32>) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  affine.for %k = 0 to 4 {
    %sum = affine.for %i = 0 to #reverse(%k) iter_args(%s = %zero) -> (i32) {
      %next = arith.addi %s, %one : i32
      affine.yield %next : i32
    }
    affine.store %sum, %out[%k] : memref<4xi32>
  }
  return
}

// CHECK-LABEL: func.func @varying_lower_bound(
// CHECK: affine.for %{{.*}} = 0 to 4 {
// CHECK: affine.store
func.func @varying_lower_bound(%out: memref<4xi32>) {
  %one = arith.constant 1 : i32
  affine.for %k = 0 to 4 {
    affine.for %i = #id(%k) to 3 {
      affine.store %one, %out[%k] : memref<4xi32>
    }
  }
  return
}

// The bound depends on %j through affine.apply. Only %k can be vectorized.
// CHECK-LABEL: func.func @varying_apply(
// CHECK: affine.for %{{.*}} = 0 to 4 step 4 {
// CHECK: affine.for %{{.*}} = 0 to 4 {
// CHECK: vector.transfer_write
// VEC2D-LABEL: func.func @varying_apply(
// VEC2D: affine.for %{{.*}} = 0 to 4 {
// VEC2D: affine.for %{{.*}} = 0 to 4 {
// VEC2D: affine.store
func.func @varying_apply(%out: memref<4x4xi32>) {
  %one = arith.constant 1 : i32
  affine.for %k = 0 to 4 {
    affine.for %j = 0 to 4 {
      %end = affine.apply #reverse(%j)
      affine.for %i = 1 to #id(%end) {
        affine.store %one, %out[%k, %j] : memref<4x4xi32>
      }
    }
  }
  return
}

// An affine.apply defined inside the outer loop may still be uniform.
// CHECK-LABEL: func.func @uniform_apply(
// CHECK: affine.for %{{.*}} = 0 to 4 step 4 {
// CHECK: vector.transfer_write
func.func @uniform_apply(%out: memref<4xi32>, %n: index) {
  %one = arith.constant 1 : i32
  affine.for %k = 0 to 4 {
    %end = affine.apply #reverse(%n)
    affine.for %i = 1 to #id(%end) {
      affine.store %one, %out[%k] : memref<4xi32>
    }
  }
  return
}
