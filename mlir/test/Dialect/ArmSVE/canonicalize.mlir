// RUN: mlir-opt %s -canonicalize -split-input-file | FileCheck %s

// Inactive lanes of the masked ops take the value of the first data operand,
// so canonicalization must not move a constant first operand to the end.

// CHECK-LABEL: func @masked_addi_keeps_operand_order
// CHECK-SAME:    %[[MASK:.*]]: vector<[4]xi1>, %[[X:.*]]: vector<[4]xi32>
// CHECK:         %[[C:.*]] = arith.constant dense<7> : vector<[4]xi32>
// CHECK:         arm_sve.masked.addi %[[MASK]], %[[C]], %[[X]]
func.func @masked_addi_keeps_operand_order(%m: vector<[4]xi1>, %x: vector<[4]xi32>) -> vector<[4]xi32> {
  %c = arith.constant dense<7> : vector<[4]xi32>
  %r = arm_sve.masked.addi %m, %c, %x : vector<[4]xi1>, vector<[4]xi32>
  return %r : vector<[4]xi32>
}

// -----

// CHECK-LABEL: func @masked_muli_keeps_operand_order
// CHECK-SAME:    %[[MASK:.*]]: vector<[4]xi1>, %[[X:.*]]: vector<[4]xi32>
// CHECK:         %[[C:.*]] = arith.constant dense<7> : vector<[4]xi32>
// CHECK:         arm_sve.masked.muli %[[MASK]], %[[C]], %[[X]]
func.func @masked_muli_keeps_operand_order(%m: vector<[4]xi1>, %x: vector<[4]xi32>) -> vector<[4]xi32> {
  %c = arith.constant dense<7> : vector<[4]xi32>
  %r = arm_sve.masked.muli %m, %c, %x : vector<[4]xi1>, vector<[4]xi32>
  return %r : vector<[4]xi32>
}

// -----

// CHECK-LABEL: func @masked_addf_keeps_operand_order
// CHECK-SAME:    %[[MASK:.*]]: vector<[4]xi1>, %[[X:.*]]: vector<[4]xf32>
// CHECK:         %[[C:.*]] = arith.constant dense<7.000000e+00> : vector<[4]xf32>
// CHECK:         arm_sve.masked.addf %[[MASK]], %[[C]], %[[X]]
func.func @masked_addf_keeps_operand_order(%m: vector<[4]xi1>, %x: vector<[4]xf32>) -> vector<[4]xf32> {
  %c = arith.constant dense<7.0> : vector<[4]xf32>
  %r = arm_sve.masked.addf %m, %c, %x : vector<[4]xi1>, vector<[4]xf32>
  return %r : vector<[4]xf32>
}

// -----

// CHECK-LABEL: func @masked_mulf_keeps_operand_order
// CHECK-SAME:    %[[MASK:.*]]: vector<[4]xi1>, %[[X:.*]]: vector<[4]xf32>
// CHECK:         %[[C:.*]] = arith.constant dense<7.000000e+00> : vector<[4]xf32>
// CHECK:         arm_sve.masked.mulf %[[MASK]], %[[C]], %[[X]]
func.func @masked_mulf_keeps_operand_order(%m: vector<[4]xi1>, %x: vector<[4]xf32>) -> vector<[4]xf32> {
  %c = arith.constant dense<7.0> : vector<[4]xf32>
  %r = arm_sve.masked.mulf %m, %c, %x : vector<[4]xi1>, vector<[4]xf32>
  return %r : vector<[4]xf32>
}
