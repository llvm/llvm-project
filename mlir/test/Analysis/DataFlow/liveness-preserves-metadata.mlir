// Compare the printed IR with and without liveness analysis. Simulating a
// fold during analysis must leave the IR unchanged.
// RUN: mlir-opt %s -o %t
// RUN: mlir-opt %s -test-liveness-analysis | diff %t -
// RUN: mlir-opt %s -remove-dead-values | FileCheck %s

// The dynamic size guards a runtime assertion.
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

// Both results of the rank-zero extract are live: the store uses the base
// buffer and the function returns the offset.
// CHECK-LABEL: func.func @rank_zero(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<i32>, %[[VALUE:[^:]+]]: i32
// CHECK: %[[BASE:[^,]+]], %[[OFFSET:[^ ]+]] = memref.extract_strided_metadata %[[SRC]] :
// CHECK: memref.store %[[VALUE]], %[[BASE]][] : memref<i32>
// CHECK: return %[[OFFSET]] : index
func.func @rank_zero(%src: memref<i32>, %value: i32) -> index {
  %base, %offset = memref.extract_strided_metadata %src
      : memref<i32> -> memref<i32>, index
  memref.store %value, %base[] : memref<i32>
  return %offset : index
}
