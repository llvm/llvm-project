// RUN: mlir-opt %s -o %t
// RUN: mlir-opt %s -test-liveness-analysis | diff %t -
// RUN: mlir-opt %s -remove-dead-values | FileCheck %s

// Simulating a fold must leave both the metadata operation and the uses of
// its static and dynamic results intact. The dynamic size guards a runtime
// assertion.
// CHECK-LABEL: func.func @metadata(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<4x?xi32>, %[[N:[^:]+]]: index
// CHECK: %{{[^,]+}}, %{{[^,]+}}, %[[SIZES:[^:]+]]:2, %{{[^:]+}}:2 = memref.extract_strided_metadata %[[SRC]]
// CHECK: %[[MATCH:[^ ]+]] = arith.cmpi eq, %[[SIZES]]#1, %[[N]]
// CHECK: cf.assert %[[MATCH]]
func.func @metadata(%src: memref<4x?xi32>, %n: index) -> (index, index, index) {
  %base, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %src
      : memref<4x?xi32> -> memref<i32>, index, index, index, index, index
  %matches = arith.cmpi eq, %sizes#1, %n : index
  cf.assert %matches, "unexpected extent"
  return %sizes#0, %sizes#1, %offset : index, index, index
}

// A rank-zero memref has only base and offset results.
// CHECK-LABEL: func.func @rank_zero(
// CHECK: memref.store
// CHECK: return %{{.*}} : index
func.func @rank_zero(%src: memref<i32>, %value: i32) -> index {
  %base, %offset = memref.extract_strided_metadata %src
      : memref<i32> -> memref<i32>, index
  memref.store %value, %base[] : memref<i32>
  return %offset : index
}
