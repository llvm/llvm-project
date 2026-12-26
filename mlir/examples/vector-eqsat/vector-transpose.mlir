// RUN: vector-eqsat --vector-eqsat %s | FileCheck %s
// mlir-opt vector-transpose.mlir -test-vector-sink-patterns -canonicalize -cse

// CHECK-LABEL: func.func @mixed(
// CHECK-NEXT: vector.transpose
// CHECK-NEXT: arith.addi
// CHECK-NEXT: return
func.func @mixed(%a: vector<4x8xi32>, %b: vector<8x4xi32>) -> vector<4x8xi32> {
  %at = vector.transpose %a, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %sum = arith.addi %at, %b : vector<8x4xi32>
  %out = vector.transpose %sum, [1, 0] : vector<8x4xi32> to vector<4x8xi32>
  return %out : vector<4x8xi32>
}

// CHECK-LABEL: func.func @private_inputs(
// CHECK-NEXT: arith.addi
// CHECK-NEXT: vector.transpose
// CHECK-NEXT: return
func.func @private_inputs(%a: vector<4x8xi32>, %b: vector<4x8xi32>)
    -> vector<8x4xi32> {
  %at = vector.transpose %a, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %bt = vector.transpose %b, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %sum = arith.addi %at, %bt : vector<8x4xi32>
  return %sum : vector<8x4xi32>
}

// CHECK-LABEL: func.func @shared_inputs(
// CHECK-NEXT: vector.transpose
// CHECK-NEXT: vector.transpose
// CHECK-NEXT: arith.addi
// CHECK-NEXT: return
func.func @shared_inputs(%a: vector<4x8xi32>, %b: vector<4x8xi32>)
    -> (vector<8x4xi32>, vector<8x4xi32>, vector<8x4xi32>) {
  %at = vector.transpose %a, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %bt = vector.transpose %b, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %sum = arith.addi %at, %bt : vector<8x4xi32>
  return %sum, %at, %bt : vector<8x4xi32>, vector<8x4xi32>, vector<8x4xi32>
}

// Recomputing the sum costs less than transposing it when both input
// transposes are already required.
// CHECK-LABEL: func.func @both_layouts(
// CHECK-NEXT: %[[A:.*]] = vector.transpose %arg0,
// CHECK-NEXT: %[[B:.*]] = vector.transpose %arg1,
// CHECK-NEXT: %[[S:.*]] = arith.addi %arg0, %arg1
// CHECK-NEXT: %[[T:.*]] = arith.addi %[[A]], %[[B]]
// CHECK-NEXT: return %[[A]], %[[B]], %[[S]], %[[T]]
func.func @both_layouts(%a: vector<4x8xi32>, %b: vector<4x8xi32>)
    -> (vector<8x4xi32>, vector<8x4xi32>, vector<4x8xi32>, vector<8x4xi32>) {
  %at = vector.transpose %a, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %bt = vector.transpose %b, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %s = arith.addi %a, %b : vector<4x8xi32>
  %t = vector.transpose %s, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  return %at, %bt, %s, %t :
      vector<8x4xi32>, vector<8x4xi32>, vector<4x8xi32>, vector<8x4xi32>
}

// CHECK-LABEL: func.func @cancel(
// CHECK-NEXT: return %arg0
func.func @cancel(%a: vector<4x8xi32>) -> vector<4x8xi32> {
  %t = vector.transpose %a, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %u = vector.transpose %t, [1, 0] : vector<8x4xi32> to vector<4x8xi32>
  return %u : vector<4x8xi32>
}

// CHECK-LABEL: func.func @skip_flags(
// CHECK-NEXT: vector.transpose
// CHECK-NEXT: vector.transpose
// CHECK-NEXT: arith.addi {{.*}} overflow<nsw>
func.func @skip_flags(%a: vector<4x8xi32>, %b: vector<4x8xi32>)
    -> vector<8x4xi32> {
  %at = vector.transpose %a, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %bt = vector.transpose %b, [1, 0] : vector<4x8xi32> to vector<8x4xi32>
  %sum = arith.addi %at, %bt overflow<nsw> : vector<8x4xi32>
  return %sum : vector<8x4xi32>
}
