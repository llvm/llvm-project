// RUN: mlir-opt %s -arith-expand="include-bf16=true include-f8e8m0=true include-f4e2m1=true include-f8e5m2=true include-f8e4m3fn=true include-min-max-f=true include-min-max-i=true" -verify-diagnostics -split-input-file | FileCheck %s
// RUN: mlir-opt %s -arith-expand -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=SCHECK
// RUN: mlir-opt %s -arith-expand="include-f8e8m0=true include-f4e2m1=true" -canonicalize -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=CANON

// Test ceil divide with signed integer
// CHECK-LABEL:       func @ceildivi
// CHECK-SAME:     ([[ARG0:%.+]]: i32, [[ARG1:%.+]]: i32) -> i32 {
func.func @ceildivi(%arg0: i32, %arg1: i32) -> (i32) {
  %res = arith.ceildivsi %arg0, %arg1 : i32
  return %res : i32

// CHECK:           [[ZERO:%.+]] = arith.constant 0 : i32
// CHECK:           [[ONE:%.+]] = arith.constant 1 : i32
// CHECK:           [[DIV:%.+]] = arith.divsi %arg0, %arg1 : i32
// CHECK:           [[MUL:%.+]] = arith.muli [[DIV]], %arg1 : i32
// CHECK:           [[NEXACT:%.+]] = arith.cmpi ne, %arg0, [[MUL]] : i32
// CHECK:           [[NNEG:%.+]] = arith.cmpi slt, %arg0, [[ZERO]] : i32
// CHECK:           [[MNEG:%.+]] = arith.cmpi slt, %arg1, [[ZERO]] : i32
// CHECK:           [[SAMESIGN:%.+]] = arith.cmpi eq, [[NNEG]], [[MNEG]] : i1
// CHECK:           [[SHOULDROUND:%.+]] = arith.andi [[NEXACT]], [[SAMESIGN]] : i1
// CHECK:           [[CEIL:%.+]] = arith.addi [[DIV]], [[ONE]] : i32
// CHECK:           [[RES:%.+]] = arith.select [[SHOULDROUND]], [[CEIL]], [[DIV]] : i32
}

// -----

// Test ceil divide with index type
// CHECK-LABEL:       func @ceildivi_index
// CHECK-SAME:     ([[ARG0:%.+]]: index, [[ARG1:%.+]]: index) -> index {
func.func @ceildivi_index(%arg0: index, %arg1: index) -> (index) {
  %res = arith.ceildivsi %arg0, %arg1 : index
  return %res : index

// CHECK:           [[ZERO:%.+]] = arith.constant 0 : index
// CHECK:           [[ONE:%.+]] = arith.constant 1 : index
// CHECK:           [[DIV:%.+]] = arith.divsi %arg0, %arg1 : index
// CHECK:           [[MUL:%.+]] = arith.muli [[DIV]], %arg1 : index
// CHECK:           [[NEXACT:%.+]] = arith.cmpi ne, %arg0, [[MUL]] : index
// CHECK:           [[NNEG:%.+]] = arith.cmpi slt, %arg0, [[ZERO]] : index
// CHECK:           [[MNEG:%.+]] = arith.cmpi slt, %arg1, [[ZERO]] : index
// CHECK:           [[SAMESIGN:%.+]] = arith.cmpi eq, [[NNEG]], [[MNEG]] : i1
// CHECK:           [[SHOULDROUND:%.+]] = arith.andi [[NEXACT]], [[SAMESIGN]] : i1
// CHECK:           [[CEIL:%.+]] = arith.addi [[DIV]], [[ONE]] : index
// CHECK:           [[RES:%.+]] = arith.select [[SHOULDROUND]], [[CEIL]], [[DIV]] : index

}

// -----

// Test floor divide with signed integer
// CHECK-LABEL:       func @floordivi
// CHECK-SAME:     ([[ARG0:%.+]]: i32, [[ARG1:%.+]]: i32) -> i32 {
func.func @floordivi(%arg0: i32, %arg1: i32) -> (i32) {
  %res = arith.floordivsi %arg0, %arg1 : i32
  return %res : i32
// CHECK:   %[[QUOTIENT:.*]] = arith.divsi %arg0, %arg1 : i32
// CHECK:   %[[PRODUCT:.*]] = arith.muli %[[QUOTIENT]], %arg1 : i32
// CHECK:   %[[NOT_EQ_PRODUCT:.*]] = arith.cmpi ne, %arg0, %[[PRODUCT]] : i32
// CHECK-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK:   %[[NEG_DIVISOR:.*]] = arith.cmpi slt, %arg0, %[[ZERO]] : i32
// CHECK:   %[[NEG_DIVIDEND:.*]] = arith.cmpi slt, %arg1, %[[ZERO]] : i32
// CHECK:   %[[OPPOSITE_SIGN:.*]] = arith.cmpi ne, %[[NEG_DIVISOR]], %[[NEG_DIVIDEND]] : i1
// CHECK:   %[[CONDITION:.*]] = arith.andi %[[NOT_EQ_PRODUCT]], %[[OPPOSITE_SIGN]] : i1
// CHECK-DAG:   %[[NEG_ONE:.*]] = arith.constant -1 : i32
// CHECK:   %[[MINUS_ONE:.*]] = arith.addi %[[QUOTIENT]], %[[NEG_ONE]] : i32
// CHECK:   %[[RES:.*]] = arith.select %[[CONDITION]], %[[MINUS_ONE]], %[[QUOTIENT]] : i32
}

// -----

// Test floor divide with index type
// CHECK-LABEL:       func @floordivi_index
// CHECK-SAME:     ([[ARG0:%.+]]: index, [[ARG1:%.+]]: index) -> index {
func.func @floordivi_index(%arg0: index, %arg1: index) -> (index) {
  %res = arith.floordivsi %arg0, %arg1 : index
  return %res : index
// CHECK:   %[[QUOTIENT:.*]] = arith.divsi %arg0, %arg1 : index
// CHECK:   %[[PRODUCT:.*]] = arith.muli %[[QUOTIENT]], %arg1 : index
// CHECK:   %[[NOT_EQ_PRODUCT:.*]] = arith.cmpi ne, %arg0, %[[PRODUCT]] : index
// CHECK-DAG:   %[[ZERO:.*]] = arith.constant 0 : index
// CHECK:   %[[NEG_DIVISOR:.*]] = arith.cmpi slt, %arg0, %[[ZERO]] : index
// CHECK:   %[[NEG_DIVIDEND:.*]] = arith.cmpi slt, %arg1, %[[ZERO]] : index
// CHECK:   %[[OPPOSITE_SIGN:.*]] = arith.cmpi ne, %[[NEG_DIVISOR]], %[[NEG_DIVIDEND]] : i1
// CHECK:   %[[CONDITION:.*]] = arith.andi %[[NOT_EQ_PRODUCT]], %[[OPPOSITE_SIGN]] : i1
// CHECK:   %[[NEG_ONE:.*]] = arith.constant -1 : index
// CHECK-DAG:   %[[MINUS_ONE:.*]] = arith.addi %[[QUOTIENT]], %[[NEG_ONE]] : index
// CHECK:   %[[RES:.*]] = arith.select %[[CONDITION]], %[[MINUS_ONE]], %[[QUOTIENT]] : index
}

// -----

// Test floor divide with vector
// CHECK-LABEL:   func.func @floordivi_vec(
// CHECK-SAME:                             %[[VAL_0:.*]]: vector<4xi32>,
// CHECK-SAME:                             %[[VAL_1:.*]]: vector<4xi32>) -> vector<4xi32> {
func.func @floordivi_vec(%arg0: vector<4xi32>, %arg1: vector<4xi32>) -> (vector<4xi32>) {
  %res = arith.floordivsi %arg0, %arg1 : vector<4xi32>
  return %res : vector<4xi32>
// CHECK:   %[[QUOTIENT:.*]] = arith.divsi %arg0, %arg1 : vector<4xi32>
// CHECK:   %[[PRODUCT:.*]] = arith.muli %[[QUOTIENT]], %arg1 : vector<4xi32>
// CHECK:   %[[NOT_EQ_PRODUCT:.*]] = arith.cmpi ne, %arg0, %[[PRODUCT]] : vector<4xi32>
// CHECK-DAG:   %[[ZERO:.*]] = arith.constant dense<0> : vector<4xi32>
// CHECK:   %[[NEG_DIVISOR:.*]] = arith.cmpi slt, %arg0, %[[ZERO]] : vector<4xi32>
// CHECK:   %[[NEG_DIVIDEND:.*]] = arith.cmpi slt, %arg1, %[[ZERO]] : vector<4xi32>
// CHECK:   %[[OPPOSITE_SIGN:.*]] = arith.cmpi ne, %[[NEG_DIVISOR]], %[[NEG_DIVIDEND]] : vector<4xi1>
// CHECK:   %[[CONDITION:.*]] = arith.andi %[[NOT_EQ_PRODUCT]], %[[OPPOSITE_SIGN]] : vector<4xi1>
// CHECK-DAG:   %[[NEG_ONE:.*]] = arith.constant dense<-1> : vector<4xi32>
// CHECK:   %[[MINUS_ONE:.*]] = arith.addi %[[QUOTIENT]], %[[NEG_ONE]] : vector<4xi32>
// CHECK:   %[[RES:.*]] = arith.select %[[CONDITION]], %[[MINUS_ONE]], %[[QUOTIENT]] : vector<4xi1>, vector<4xi32>
}

// -----

// Test ceil divide with unsigned integer
// CHECK-LABEL:       func @ceildivui
// CHECK-SAME:     ([[ARG0:%.+]]: i32, [[ARG1:%.+]]: i32) -> i32 {
func.func @ceildivui(%arg0: i32, %arg1: i32) -> (i32) {
  %res = arith.ceildivui %arg0, %arg1 : i32
  return %res : i32
// CHECK:           [[ZERO:%.+]] = arith.constant 0 : i32
// CHECK:           [[ISZERO:%.+]] = arith.cmpi eq, %arg0, [[ZERO]] : i32
// CHECK:           [[ONE:%.+]] = arith.constant 1 : i32
// CHECK:           [[SUB:%.+]] = arith.subi %arg0, [[ONE]] : i32
// CHECK:           [[DIV:%.+]] = arith.divui [[SUB]], %arg1 : i32
// CHECK:           [[REM:%.+]] = arith.addi [[DIV]], [[ONE]] : i32
// CHECK:           [[RES:%.+]] = arith.select [[ISZERO]], [[ZERO]], [[REM]] : i32
}

// -----

// Test unsigned ceil divide with index
// CHECK-LABEL:       func @ceildivui_index
// CHECK-SAME:     ([[ARG0:%.+]]: index, [[ARG1:%.+]]: index) -> index {
func.func @ceildivui_index(%arg0: index, %arg1: index) -> (index) {
  %res = arith.ceildivui %arg0, %arg1 : index
  return %res : index
// CHECK:           [[ZERO:%.+]] = arith.constant 0 : index
// CHECK:           [[ISZERO:%.+]] = arith.cmpi eq, %arg0, [[ZERO]] : index
// CHECK:           [[ONE:%.+]] = arith.constant 1 : index
// CHECK:           [[SUB:%.+]] = arith.subi %arg0, [[ONE]] : index
// CHECK:           [[DIV:%.+]] = arith.divui [[SUB]], %arg1 : index
// CHECK:           [[REM:%.+]] = arith.addi [[DIV]], [[ONE]] : index
// CHECK:           [[RES:%.+]] = arith.select [[ISZERO]], [[ZERO]], [[REM]] : index
}

// -----

// CHECK-LABEL: func @maximumf
func.func @maximumf(%a: f32, %b: f32) -> f32 {
  %result = arith.maximumf %a, %b : f32
  return %result : f32
}
// CHECK-SAME: %[[LHS:.*]]: f32, %[[RHS:.*]]: f32)
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ugt, %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-NEXT: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : f32
// CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : f32
// CHECK-NEXT: %[[EQUAL_VALUE:.*]] = arith.select %[[NEGATIVE]], %[[RHS]], %[[LHS]] : f32
// CHECK-NEXT: %[[SIGNED_SELECT:.*]] = arith.select %[[EQUAL]], %[[EQUAL_VALUE]], %[[SELECT]] : f32
// CHECK-NEXT: %[[IS_NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[IS_NAN]], %[[RHS]], %[[SIGNED_SELECT]] : f32
// CHECK-NEXT: return %[[RESULT]] : f32

// -----

// CHECK-LABEL: func @maximumf_vector
func.func @maximumf_vector(%a: vector<4xf16>, %b: vector<4xf16>) -> vector<4xf16> {
  %result = arith.maximumf %a, %b : vector<4xf16>
  return %result : vector<4xf16>
}
// CHECK-SAME: %[[LHS:.*]]: vector<4xf16>, %[[RHS:.*]]: vector<4xf16>)
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ugt, %[[LHS]], %[[RHS]] : vector<4xf16>
// CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]]
// CHECK-NEXT: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : vector<4xf16>
// CHECK-NEXT: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : vector<4xf16>
// CHECK-NEXT: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<4xf16>
// CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : vector<4xf16>
// CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : vector<4xf16>
// CHECK-NEXT: %[[EQUAL_VALUE:.*]] = arith.select %[[NEGATIVE]], %[[RHS]], %[[LHS]] : vector<4xi1>, vector<4xf16>
// CHECK-NEXT: %[[SIGNED_SELECT:.*]] = arith.select %[[EQUAL]], %[[EQUAL_VALUE]], %[[SELECT]] : vector<4xi1>, vector<4xf16>
// CHECK-NEXT: %[[IS_NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]] : vector<4xf16>
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[IS_NAN]], %[[RHS]], %[[SIGNED_SELECT]]
// CHECK-NEXT: return %[[RESULT]] : vector<4xf16>

// -----

// CHECK-LABEL: func @maxnumf
func.func @maxnumf(%a: f32, %b: f32) -> f32 {
  %result = arith.maxnumf %a, %b : f32
  return %result : f32
}

// CHECK-SAME: %[[LHS:.*]]: f32, %[[RHS:.*]]: f32)
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ugt, %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[IS_NAN:.*]] = arith.cmpf uno, %[[LHS]], %[[LHS]] : f32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[IS_NAN]], %[[RHS]], %[[SELECT]] : f32
// CHECK-NEXT: return %[[RESULT]] : f32

// -----

// CHECK-LABEL: func @minimumf
func.func @minimumf(%a: f32, %b: f32) -> f32 {
  %result = arith.minimumf %a, %b : f32
  return %result : f32
}

// CHECK-SAME: %[[LHS:.*]]: f32, %[[RHS:.*]]: f32)
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ult, %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-NEXT: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : f32
// CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : f32
// CHECK-NEXT: %[[EQUAL_VALUE:.*]] = arith.select %[[NEGATIVE]], %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[SIGNED_SELECT:.*]] = arith.select %[[EQUAL]], %[[EQUAL_VALUE]], %[[SELECT]] : f32
// CHECK-NEXT: %[[IS_NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[IS_NAN]], %[[RHS]], %[[SIGNED_SELECT]] : f32
// CHECK-NEXT: return %[[RESULT]] : f32

// -----

// CHECK-LABEL: func @minimumf_vector
func.func @minimumf_vector(%a: vector<4xf16>, %b: vector<4xf16>) -> vector<4xf16> {
  %result = arith.minimumf %a, %b : vector<4xf16>
  return %result : vector<4xf16>
}
// CHECK-SAME: %[[LHS:.*]]: vector<4xf16>, %[[RHS:.*]]: vector<4xf16>)
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ult, %[[LHS]], %[[RHS]] : vector<4xf16>
// CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]]
// CHECK-NEXT: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : vector<4xf16>
// CHECK-NEXT: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : vector<4xf16>
// CHECK-NEXT: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<4xf16>
// CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : vector<4xf16>
// CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : vector<4xf16>
// CHECK-NEXT: %[[EQUAL_VALUE:.*]] = arith.select %[[NEGATIVE]], %[[LHS]], %[[RHS]] : vector<4xi1>, vector<4xf16>
// CHECK-NEXT: %[[SIGNED_SELECT:.*]] = arith.select %[[EQUAL]], %[[EQUAL_VALUE]], %[[SELECT]] : vector<4xi1>, vector<4xf16>
// CHECK-NEXT: %[[IS_NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]] : vector<4xf16>
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[IS_NAN]], %[[RHS]], %[[SIGNED_SELECT]]
// CHECK-NEXT: return %[[RESULT]] : vector<4xf16>

// -----

// CHECK-LABEL: func @min_max_static_tensor
// CHECK-SAME: (%[[LHS:[^ ]+]]: tensor<2x3xf32>, %[[RHS:[^ ]+]]: tensor<2x3xf32>)
func.func @min_max_static_tensor(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  // CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ugt, %[[LHS]], %[[RHS]] : tensor<2x3xf32>
  // CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : tensor<2x3xi1>, tensor<2x3xf32>
  // CHECK-NEXT: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : tensor<2x3xf32>
  // CHECK-NEXT: %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<2x3xf32>
  // CHECK-NEXT: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<2x3xf32>
  // CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : tensor<2x3xf32>
  // CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : tensor<2x3xf32>
  // CHECK-NEXT: %[[TIE:.*]] = arith.select %[[NEGATIVE]], %[[RHS]], %[[LHS]] : tensor<2x3xi1>, tensor<2x3xf32>
  // CHECK-NEXT: %[[ORDERED:.*]] = arith.select %[[EQUAL]], %[[TIE]], %[[SELECT]]
  // CHECK-NEXT: %[[NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]]
  // CHECK-NEXT: %[[MAX:.*]] = arith.select %[[NAN]], %[[RHS]], %[[ORDERED]]
  %max = arith.maximumf %a, %b : tensor<2x3xf32>
  // CHECK-NEXT: arith.cmpf ult, %[[LHS]], %[[RHS]]
  // CHECK: %[[MIN_ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<2x3xf32>
  // CHECK-NEXT: %[[MIN_ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<2x3xf32>
  // CHECK-NEXT: %[[MIN_SIGN:.*]] = math.copysign %[[MIN_ONE]], %[[LHS]] : tensor<2x3xf32>
  // CHECK-NEXT: %[[MIN_NEGATIVE:.*]] = arith.cmpf olt, %[[MIN_SIGN]], %[[MIN_ZERO]] : tensor<2x3xf32>
  // CHECK-NEXT: arith.select %[[MIN_NEGATIVE]], %[[LHS]], %[[RHS]] : tensor<2x3xi1>, tensor<2x3xf32>
  // CHECK: %[[MIN_NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]]
  // CHECK-NEXT: %[[MIN:.*]] = arith.select %[[MIN_NAN]], %[[RHS]],
  %min = arith.minimumf %a, %b : tensor<2x3xf32>
  // CHECK-NEXT: return %[[MAX]], %[[MIN]] : tensor<2x3xf32>, tensor<2x3xf32>
  return %max, %min : tensor<2x3xf32>, tensor<2x3xf32>
}

// -----

// CHECK-LABEL: func @maximumf_dynamic_tensor
func.func @maximumf_dynamic_tensor(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
  %result = arith.maximumf %a, %b : tensor<?xf32>
  return %result : tensor<?xf32>
}
// CHECK-SAME: %[[LHS:.*]]: tensor<?xf32>, %[[RHS:.*]]: tensor<?xf32>)
// CHECK: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : tensor<?xf32>
// CHECK: tensor.dim %[[LHS]],
// CHECK: %[[ONE:.*]] = tensor.splat %{{.*}}[%{{.*}}] : tensor<?xf32>
// CHECK: tensor.dim %[[LHS]],
// CHECK: %[[ZERO:.*]] = tensor.splat %{{.*}}[%{{.*}}] : tensor<?xf32>
// CHECK: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : tensor<?xf32>
// CHECK: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : tensor<?xf32>
// CHECK: %[[EQUAL_VALUE:.*]] = arith.select %[[NEGATIVE]], %[[RHS]], %[[LHS]] : tensor<?xi1>, tensor<?xf32>
// CHECK: arith.select %[[EQUAL]], %[[EQUAL_VALUE]],

// -----

// CHECK-LABEL: func @minimumf_mixed_shape_tensor
// CHECK-SAME: (%[[LHS:[^ ]+]]: tensor<?x3x?xf32>, %[[RHS:[^ ]+]]: tensor<?x3x?xf32>)
func.func @minimumf_mixed_shape_tensor(%a: tensor<?x3x?xf32>, %b: tensor<?x3x?xf32>) -> tensor<?x3x?xf32> {
  // CHECK: arith.cmpf ult, %[[LHS]], %[[RHS]] : tensor<?x3x?xf32>
  // CHECK: %[[ONE_SCALAR:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
  // CHECK-NEXT: %[[D0:.*]] = tensor.dim %[[LHS]], %[[C0]]
  // CHECK-NEXT: %[[C2:.*]] = arith.constant 2 : index
  // CHECK-NEXT: %[[D2:.*]] = tensor.dim %[[LHS]], %[[C2]]
  // CHECK-NEXT: %[[ONE:.*]] = tensor.splat %[[ONE_SCALAR]][%[[D0]], %[[D2]]] : tensor<?x3x?xf32>
  // CHECK-NEXT: %[[ZERO_SCALAR:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK-NEXT: %[[ZERO_C0:.*]] = arith.constant 0 : index
  // CHECK-NEXT: %[[ZERO_D0:.*]] = tensor.dim %[[LHS]], %[[ZERO_C0]]
  // CHECK-NEXT: %[[ZERO_C2:.*]] = arith.constant 2 : index
  // CHECK-NEXT: %[[ZERO_D2:.*]] = tensor.dim %[[LHS]], %[[ZERO_C2]]
  // CHECK-NEXT: %[[ZERO:.*]] = tensor.splat %[[ZERO_SCALAR]][%[[ZERO_D0]], %[[ZERO_D2]]] : tensor<?x3x?xf32>
  // CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : tensor<?x3x?xf32>
  // CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : tensor<?x3x?xf32>
  // CHECK-NEXT: arith.select %[[NEGATIVE]], %[[LHS]], %[[RHS]] : tensor<?x3x?xi1>, tensor<?x3x?xf32>
  %result = arith.minimumf %a, %b : tensor<?x3x?xf32>
  return %result : tensor<?x3x?xf32>
}

// -----

// CHECK-LABEL: func @min_max_unranked_tensor
// CHECK-SAME: (%[[LHS:[^ ]+]]: tensor<*xf32>, %[[RHS:[^ ]+]]: tensor<*xf32>)
func.func @min_max_unranked_tensor(%a: tensor<*xf32>, %b: tensor<*xf32>) -> (tensor<*xf32>, tensor<*xf32>) {
  // CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ugt, %[[LHS]], %[[RHS]] : tensor<*xf32>
  // CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : tensor<*xi1>, tensor<*xf32>
  // CHECK-NEXT: %[[EQUAL:.*]] = arith.cmpf oeq, %[[LHS]], %[[RHS]] : tensor<*xf32>
  // CHECK-NEXT: %[[SHAPE:.*]] = shape.shape_of %[[LHS]] : tensor<*xf32> -> tensor<?xindex>
  // CHECK-NEXT: %[[SIZE:.*]] = shape.num_elements %[[SHAPE]] : tensor<?xindex> -> index
  // CHECK-NEXT: %[[ONE_SCALAR:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK-NEXT: %[[ONE_FLAT:.*]] = tensor.splat %[[ONE_SCALAR]][%[[SIZE]]] : tensor<?xf32>
  // CHECK-NEXT: %[[ONE:.*]] = tensor.reshape %[[ONE_FLAT]](%[[SHAPE]]) : (tensor<?xf32>, tensor<?xindex>) -> tensor<*xf32>
  // CHECK-NEXT: %[[ZERO_SCALAR:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK-NEXT: %[[ZERO_FLAT:.*]] = tensor.splat %[[ZERO_SCALAR]][%[[SIZE]]] : tensor<?xf32>
  // CHECK-NEXT: %[[ZERO:.*]] = tensor.reshape %[[ZERO_FLAT]](%[[SHAPE]]) : (tensor<?xf32>, tensor<?xindex>) -> tensor<*xf32>
  // CHECK-NEXT: %[[SIGN:.*]] = math.copysign %[[ONE]], %[[LHS]] : tensor<*xf32>
  // CHECK-NEXT: %[[NEGATIVE:.*]] = arith.cmpf olt, %[[SIGN]], %[[ZERO]] : tensor<*xf32>
  // CHECK-NEXT: %[[TIE:.*]] = arith.select %[[NEGATIVE]], %[[RHS]], %[[LHS]] : tensor<*xi1>, tensor<*xf32>
  // CHECK-NEXT: %[[ORDERED:.*]] = arith.select %[[EQUAL]], %[[TIE]], %[[SELECT]]
  // CHECK-NEXT: %[[NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]]
  // CHECK-NEXT: %[[MAX:.*]] = arith.select %[[NAN]], %[[RHS]], %[[ORDERED]]
  %max = arith.maximumf %a, %b : tensor<*xf32>
  // CHECK-NEXT: arith.cmpf ult, %[[LHS]], %[[RHS]] : tensor<*xf32>
  // CHECK: %[[MIN_SIGN:.*]] = math.copysign %{{.*}}, %[[LHS]] : tensor<*xf32>
  // CHECK-NEXT: %[[MIN_NEGATIVE:.*]] = arith.cmpf olt, %[[MIN_SIGN]], %{{.*}} : tensor<*xf32>
  // CHECK-NEXT: arith.select %[[MIN_NEGATIVE]], %[[LHS]], %[[RHS]] : tensor<*xi1>, tensor<*xf32>
  // CHECK: %[[MIN_NAN:.*]] = arith.cmpf uno, %[[RHS]], %[[RHS]]
  // CHECK-NEXT: %[[MIN:.*]] = arith.select %[[MIN_NAN]], %[[RHS]],
  %min = arith.minimumf %a, %b : tensor<*xf32>
  // CHECK-NEXT: return %[[MAX]], %[[MIN]] : tensor<*xf32>, tensor<*xf32>
  return %max, %min : tensor<*xf32>, tensor<*xf32>
}

// -----

// CHECK-LABEL: func @minnumf
func.func @minnumf(%a: f32, %b: f32) -> f32 {
  %result = arith.minnumf %a, %b : f32
  return %result : f32
}

// CHECK-SAME: %[[LHS:.*]]: f32, %[[RHS:.*]]: f32)
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpf ult, %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[SELECT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT: %[[IS_NAN:.*]] = arith.cmpf uno, %[[LHS]], %[[LHS]] : f32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[IS_NAN]], %[[RHS]], %[[SELECT]] : f32
// CHECK-NEXT: return %[[RESULT]] : f32

// -----

func.func @truncf_f32(%arg0 : f32) -> bf16 {
    %0 = arith.truncf %arg0 : f32 to bf16
    return %0 : bf16
}

// CHECK-LABEL: @truncf_f32
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : i32
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : i32
// CHECK-DAG: %[[C7FC0_i16:.+]] = arith.constant 32704 : i16
// CHECK-DAG: %[[C7FFF:.+]] = arith.constant 32767 : i32
// CHECK-DAG: %[[ISNAN:.+]] = arith.cmpf une, %arg0, %arg0 : f32
// CHECK-DAG: %[[BITCAST:.+]] = arith.bitcast %arg0 : f32 to i32
// CHECK-DAG: %[[SHRUI:.+]] = arith.shrui %[[BITCAST]], %[[C16]] : i32
// CHECK-DAG: %[[BIT16:.+]] = arith.andi %[[SHRUI]], %[[C1]] : i32
// CHECK-DAG: %[[ROUNDING_BIAS:.+]] = arith.addi %[[BIT16]], %[[C7FFF]] : i32
// CHECK-DAG: %[[BIASED:.+]] = arith.addi %[[BITCAST]], %[[ROUNDING_BIAS]] : i32
// CHECK-DAG: %[[BIASED_SHIFTED:.+]] = arith.shrui %[[BIASED]], %[[C16]] : i32
// CHECK-DAG: %[[NORMAL_CASE_RESULT_i16:.+]] = arith.trunci %[[BIASED_SHIFTED]] : i32 to i16
// CHECK-DAG: %[[SELECT:.+]] = arith.select %[[ISNAN]], %[[C7FC0_i16]], %[[NORMAL_CASE_RESULT_i16]] : i16
// CHECK-DAG: %[[RESULT:.+]] = arith.bitcast %[[SELECT]] : i16 to bf16
// CHECK: return %[[RESULT]]

// -----

func.func @truncf_vector_f32(%arg0 : vector<4xf32>) -> vector<4xbf16> {
    %0 = arith.truncf %arg0 : vector<4xf32> to vector<4xbf16>
    return %0 : vector<4xbf16>
}

// CHECK-LABEL: @truncf_vector_f32
// CHECK-NOT: arith.truncf

// -----
func.func @truncf_f32_to_f8E8M0FNU(%arg0 : f32) -> f8E8M0FNU {
    %0 = arith.truncf %arg0 : f32 to f8E8M0FNU
    return %0 : f8E8M0FNU
}
// CHECK-LABEL: @truncf_f32_to_f8E8M0FNU
// CHECK: %[[BITCAST:.+]] = arith.bitcast %arg0 : f32 to i32
// CHECK: %[[C23_i32:.+]] = arith.constant 23 : i32
// CHECK: %[[SHRUI:.+]] = arith.shrui %[[BITCAST]], %[[C23_i32]] : i32
// CHECK: %[[TRUNCI:.+]] = arith.trunci %[[SHRUI]] : i32 to i8
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[TRUNCI]] : i8 to f8E8M0FNU
// CHECK: return %[[RESULT]]

// -----

func.func @truncf_f16_to_f8E8M0FNU(%arg0 : f16) -> f8E8M0FNU {
    %0 = arith.truncf %arg0 : f16 to f8E8M0FNU
    return %0 : f8E8M0FNU
}
// CHECK-LABEL: @truncf_f16_to_f8E8M0FNU
// CHECK: %[[EXTF:.+]] = arith.extf %arg0 : f16 to f32
// CHECK: %[[BITCAST:.+]] = arith.bitcast %[[EXTF]] : f32 to i32
// CHECK: %[[C23_i32:.+]] = arith.constant 23 : i32
// CHECK: %[[SHRUI:.+]] = arith.shrui %[[BITCAST]], %[[C23_i32]] : i32
// CHECK: %[[TRUNCI:.+]] = arith.trunci %[[SHRUI]] : i32 to i8
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[TRUNCI]] : i8 to f8E8M0FNU
// CHECK: return %[[RESULT]]

// -----

func.func @truncf_vector_f32_to_f8E8M0FNU(%arg0 : vector<4xf32>) -> vector<4xf8E8M0FNU> {
    %0 = arith.truncf %arg0 : vector<4xf32> to vector<4xf8E8M0FNU>
    return %0 : vector<4xf8E8M0FNU>
}

// CHECK-LABEL: @truncf_vector_f32_to_f8E8M0FNU
// CHECK-NOT: arith.truncf

// -----

func.func @truncf_vector_f16_to_f8E8M0FNU(%arg0 : vector<4xf16>) -> vector<4xf8E8M0FNU> {
    %0 = arith.truncf %arg0 : vector<4xf16> to vector<4xf8E8M0FNU>
    return %0 : vector<4xf8E8M0FNU>
}

// CHECK-LABEL: @truncf_vector_f16_to_f8E8M0FNU
// CHECK-NOT: arith.truncf

// -----

func.func @truncf_vector_bf16_to_f8E8M0FNU(%arg0 : vector<4xbf16>) -> vector<4xf8E8M0FNU> {
    %0 = arith.truncf %arg0 : vector<4xbf16> to vector<4xf8E8M0FNU>
    return %0 : vector<4xf8E8M0FNU>
}

// CHECK-LABEL: @truncf_vector_bf16_to_f8E8M0FNU
// CHECK-NOT: arith.truncf
// CHECK: return

// -----

// The widening keeps only nnan: with contract, ExtFOp::fold would cancel it
// against a contract truncf producing %arg0, skipping its rounding.
func.func @truncf_f16_to_f8E8M0FNU_fastmath(%arg0 : f16) -> f8E8M0FNU {
    %0 = arith.truncf %arg0 fastmath<nnan,contract> : f16 to f8E8M0FNU
    return %0 : f8E8M0FNU
}
// CHECK-LABEL: @truncf_f16_to_f8E8M0FNU_fastmath
// CHECK: arith.extf %arg0 fastmath<nnan> : f16 to f32

// -----

// The f16 -> f8E8M0FNU expansion widens %h to f32 and reads the exponent from
// its bits. If the widening kept 'contract', ExtFOp::fold would cancel it
// against the contract truncf that produced %h, and the exponent would come
// from %x before its rounding to f16: f32 2 - 2^-11 rounds to 2.0 in f16, so it
// must give 2^1, not 2^0.

// CANON-LABEL: @truncf_f8E8M0FNU_after_contract_truncf
// CANON: %[[H:.+]] = arith.truncf %{{.+}} fastmath<contract> : f32 to f16
// CANON: arith.extf %[[H]] : f16 to f32
func.func @truncf_f8E8M0FNU_after_contract_truncf(%x: f32) -> f8E8M0FNU {
  %h = arith.truncf %x fastmath<contract> : f32 to f16
  %e = arith.truncf %h fastmath<contract> : f16 to f8E8M0FNU
  return %e : f8E8M0FNU
}

// -----

func.func @scaling_truncf_f32_to_f4E2M1FN(%arg0 : f32, %arg1: f8E8M0FNU) -> f4E2M1FN {
    %0 = arith.scaling_truncf %arg0, %arg1 : f32, f8E8M0FNU to f4E2M1FN
    return %0 : f4E2M1FN
}

// SCHECK-LABEL: @scaling_truncf_f32_to_f4E2M1FN
// SCHECK: %[[SCALEF32:.+]] = arith.extf %arg1 : f8E8M0FNU to f32
// SCHECK: %[[DIVF:.+]] = arith.divf %arg0, %[[SCALEF32]] : f32
// SCHECK: %[[RESULT:.+]] = arith.truncf %[[DIVF]] : f32 to f4E2M1FN
// SCHECK: return %[[RESULT]]

// -----

func.func @scaling_truncf_vector_f16_to_f6E3M2FN(%arg0 : vector<4xf16>, %arg1: vector<4xf8E8M0FNU>) -> vector<4xf6E3M2FN> {
    %0 = arith.scaling_truncf %arg0, %arg1 : vector<4xf16>, vector<4xf8E8M0FNU> to vector<4xf6E3M2FN>
    return %0 : vector<4xf6E3M2FN>
}

// SCHECK-LABEL: @scaling_truncf_vector_f16_to_f6E3M2FN
// SCHECK: %[[SCALEF16:.+]] = arith.extf %arg1 : vector<4xf8E8M0FNU> to vector<4xf16>
// SCHECK: %[[DIVF:.+]] = arith.divf %arg0, %[[SCALEF16]] : vector<4xf16>
// SCHECK: %[[RESULT:.+]] = arith.truncf %[[DIVF]] : vector<4xf16> to vector<4xf6E3M2FN>
// SCHECK: return %[[RESULT]] : vector<4xf6E3M2FN>

// -----

func.func @scaling_truncf_propagate_rounding_mode_fast_math(%arg0 : vector<4xf16>, %arg1: vector<4xf16>) -> vector<4xf6E3M2FN> {
    %0 = arith.scaling_truncf %arg0, %arg1 to_nearest_even fastmath<fast> : vector<4xf16>, vector<4xf16> to vector<4xf6E3M2FN>
    return %0 : vector<4xf6E3M2FN>
}
// SCHECK-LABEL: @scaling_truncf_propagate_rounding_mode_fast_math
// SCHECK: %[[SCALEF8:.+]] = arith.truncf %arg1 fastmath<fast> : vector<4xf16> to vector<4xf8E8M0FNU>
// SCHECK: %[[SCALEINTY:.+]] = arith.extf %[[SCALEF8]] fastmath<fast> : vector<4xf8E8M0FNU> to vector<4xf16>
// SCHECK: %[[DIVF:.+]] = arith.divf %arg0, %[[SCALEINTY]] fastmath<fast> : vector<4xf16>
// SCHECK: %[[TRUNCF:.+]] = arith.truncf [[_:%[a-zA-Z0-9_]+]] to_nearest_even fastmath<fast> : vector<4xf16> to vector<4xf6E3M2FN>
// SCHECK: return %[[TRUNCF]] : vector<4xf6E3M2FN>

// -----

func.func @scaling_truncf_f16_to_f4E2M1FN_using_f16_scales(%arg0: f16, %arg1 : f16) -> f4E2M1FN {
    %0 = arith.scaling_truncf %arg0, %arg1 : f16, f16 to f4E2M1FN
    return %0 : f4E2M1FN
}
// SCHECK-LABEL: @scaling_truncf_f16_to_f4E2M1FN_using_f16_scales
// SCHECK: %[[SCALETRUNCF:.+]] = arith.truncf %arg1 : f16 to f8E8M0FN
// SCHECK: return

// -----
func.func @scaling_truncf_vector_f16_to_f4E2M1FN_using_f16_scales(%arg0: vector<4xf16>, %arg1 : vector<4xf16>) -> vector<4xf4E2M1FN> {
    %0 = arith.scaling_truncf %arg0, %arg1 : vector<4xf16>, vector<4xf16> to vector<4xf4E2M1FN>
    return %0 : vector<4xf4E2M1FN>
}
// SCHECK-LABEL: @scaling_truncf_vector_f16_to_f4E2M1FN_using_f16_scales
// SCHECK: %[[SCALETRUNCF:.+]] = arith.truncf %arg1 : vector<4xf16> to vector<4xf8E8M0FNU>
// SCHECK: return

// -----

func.func @invalid_scaling_truncf_to_f4E2M1FN(%arg0: f16, %arg1 : f8E5M2FNUZ) -> f4E2M1FN {
    // expected-error@+1 {{failed to legalize operation 'arith.scaling_truncf' that was explicitly marked illegal}}
    %0 = arith.scaling_truncf %arg0, %arg1 : f16, f8E5M2FNUZ to f4E2M1FN
    return %0 : f4E2M1FN
}

// -----

// 0x00 decodes to 2^-127 (the f32 subnormal 4194304) and the NaN 0xFF to the
// quiet NaN 0x7FC00000 (2143289344), as the constant folder does.
func.func @extf_f8E8M0FNU_to_f32(%arg0 : f8E8M0FNU) -> f32 {
    %0 = arith.extf %arg0 : f8E8M0FNU to f32
    return %0 : f32
}

// CHECK-LABEL: @extf_f8E8M0FNU_to_f32
// CHECK: %[[BITCAST:.+]] = arith.bitcast %arg0 : f8E8M0FNU to i8
// CHECK: %[[C23_i32:.+]] = arith.constant 23 : i32
// CHECK: %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i32
// CHECK: %[[SHLI:.+]] = arith.shli %[[EXTUI]], %[[C23_i32]] : i32
// CHECK-DAG: %[[CF8MIN:.+]] = arith.constant 0 : i8
// CHECK-DAG: %[[CF32MIN:.+]] = arith.constant 4194304 : i32
// CHECK: %[[CMP_MIN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8MIN]] : i8
// CHECK: %[[SELECT_MIN:.+]] = arith.select %[[CMP_MIN]], %[[CF32MIN]], %[[SHLI]] : i32
// CHECK-DAG: %[[CF8NAN:.+]] = arith.constant -1 : i8
// CHECK-DAG: %[[CF32NAN:.+]] = arith.constant 2143289344 : i32
// CHECK: %[[CMP_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : i8
// CHECK: %[[SELECT_NAN:.+]] = arith.select %[[CMP_NAN]], %[[CF32NAN]], %[[SELECT_MIN]] : i32
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[SELECT_NAN]] : i32 to f32
// CHECK: return %[[RESULT]]

// -----

func.func @extf_f8E8M0FNU_to_f32_no_nan(%arg0 : f8E8M0FNU) -> f32 {
    %0 = arith.extf %arg0 fastmath<nnan> : f8E8M0FNU to f32
    return %0 : f32
}

// CHECK-LABEL: @extf_f8E8M0FNU_to_f32_no_nan
// CHECK: %[[BITCAST:.+]] = arith.bitcast %arg0 : f8E8M0FNU to i8
// CHECK: %[[C23_i32:.+]] = arith.constant 23 : i32
// CHECK: %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i32
// CHECK: %[[SHLI:.+]] = arith.shli %[[EXTUI]], %[[C23_i32]] : i32
// CHECK-DAG: %[[CF8MIN:.+]] = arith.constant 0 : i8
// CHECK-DAG: %[[CF32MIN:.+]] = arith.constant 4194304 : i32
// CHECK: %[[CMP_MIN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8MIN]] : i8
// CHECK: %[[SELECT_MIN:.+]] = arith.select %[[CMP_MIN]], %[[CF32MIN]], %[[SHLI]] : i32
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[SELECT_MIN]] : i32 to f32
// CHECK: return %[[RESULT]]

// -----

func.func @extf_f8E8M0FNU_to_f16(%arg0 : f8E8M0FNU) -> f16 {
    %0 = arith.extf %arg0 : f8E8M0FNU to f16
    return %0 : f16
}

// CHECK-LABEL: @extf_f8E8M0FNU_to_f16
// CHECK: %[[BITCAST:.+]] = arith.bitcast %arg0 : f8E8M0FNU to i8
// CHECK-DAG: %[[C23_i32:.+]] = arith.constant 23 : i32
// CHECK: %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i32
// CHECK: %[[SHLI:.+]] = arith.shli %[[EXTUI]], %[[C23_i32]] : i32
// CHECK-DAG: %[[CF8MIN:.+]] = arith.constant 0 : i8
// CHECK-DAG: %[[CF32MIN:.+]] = arith.constant 4194304 : i32
// CHECK: %[[CMP_MIN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8MIN]] : i8
// CHECK: %[[SELECT_MIN:.+]] = arith.select %[[CMP_MIN]], %[[CF32MIN]], %[[SHLI]] : i32
// CHECK-DAG: %[[CF8NAN:.+]] = arith.constant -1 : i8
// CHECK-DAG: %[[CF32NAN:.+]] = arith.constant 2143289344 : i32
// CHECK: %[[CMP_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : i8
// CHECK: %[[SELECT_NAN:.+]] = arith.select %[[CMP_NAN]], %[[CF32NAN]], %[[SELECT_MIN]] : i32
// CHECK: %[[F32_RESULT:.+]] = arith.bitcast %[[SELECT_NAN]] : i32 to f32
// CHECK: %[[F16_RESULT:.+]] = arith.truncf %[[F32_RESULT]] : f32 to f16
// CHECK: return %[[F16_RESULT]]

// -----

func.func @extf_f8E8M0FNU_to_bf16(%arg0 : f8E8M0FNU) -> bf16 {
    %0 = arith.extf %arg0 : f8E8M0FNU to bf16
    return %0 : bf16
}

// bf16 takes the high half of the f32 bits (no truncf): 0x00 gives 0x0040
// (2^-127, f32 4194304) and the NaN 0xFF gives 0x7FC0 (f32 2143289344).
// CHECK-LABEL: func.func @extf_f8E8M0FNU_to_bf16(
// CHECK-SAME:      %[[ARG0:.+]]: f8E8M0FNU) -> bf16
// CHECK-NEXT:    %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : f8E8M0FNU to i8
// CHECK-NEXT:    %[[C23:.+]] = arith.constant 23 : i32
// CHECK-NEXT:    %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i32
// CHECK-NEXT:    %[[SHLI:.+]] = arith.shli %[[EXTUI]], %[[C23]] : i32
// CHECK-NEXT:    %[[CF8MIN:.+]] = arith.constant 0 : i8
// CHECK-NEXT:    %[[CF32MIN:.+]] = arith.constant 4194304 : i32
// CHECK-NEXT:    %[[IS_MIN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8MIN]] : i8
// CHECK-NEXT:    %[[SELECT_MIN:.+]] = arith.select %[[IS_MIN]], %[[CF32MIN]], %[[SHLI]] : i32
// CHECK-NEXT:    %[[CF8NAN:.+]] = arith.constant -1 : i8
// CHECK-NEXT:    %[[CF32NAN:.+]] = arith.constant 2143289344 : i32
// CHECK-NEXT:    %[[IS_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : i8
// CHECK-NEXT:    %[[SELECT_NAN:.+]] = arith.select %[[IS_NAN]], %[[CF32NAN]], %[[SELECT_MIN]] : i32
// CHECK-NEXT:    %[[C16:.+]] = arith.constant 16 : i32
// CHECK-NEXT:    %[[HIGH:.+]] = arith.shrui %[[SELECT_NAN]], %[[C16]] : i32
// CHECK-NEXT:    %[[BITS:.+]] = arith.trunci %[[HIGH]] : i32 to i16
// CHECK-NEXT:    %[[RESULT:.+]] = arith.bitcast %[[BITS]] : i16 to bf16
// CHECK-NEXT:    return %[[RESULT]] : bf16

// -----

func.func @extf_f8E8M0FNU_to_f64(%arg0 : f8E8M0FNU) -> f64 {
    %0 = arith.extf %arg0 : f8E8M0FNU to f64
    return %0 : f64
}

// A finite code c is the normal f64 2^(c - 127), built as (c + 896) << 52; the
// NaN 0xFF gives 0x7FF8000000000000 (9221120237041090560).
// CHECK-LABEL: func.func @extf_f8E8M0FNU_to_f64(
// CHECK-SAME:      %[[ARG0:.+]]: f8E8M0FNU) -> f64
// CHECK-NEXT:    %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : f8E8M0FNU to i8
// CHECK-NEXT:    %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i64
// CHECK-NEXT:    %[[C896:.+]] = arith.constant 896 : i64
// CHECK-NEXT:    %[[EXP:.+]] = arith.addi %[[EXTUI]], %[[C896]] : i64
// CHECK-NEXT:    %[[C52:.+]] = arith.constant 52 : i64
// CHECK-NEXT:    %[[BITS:.+]] = arith.shli %[[EXP]], %[[C52]] : i64
// CHECK-NEXT:    %[[CF8NAN:.+]] = arith.constant -1 : i8
// CHECK-NEXT:    %[[CF64NAN:.+]] = arith.constant 9221120237041090560 : i64
// CHECK-NEXT:    %[[IS_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : i8
// CHECK-NEXT:    %[[SELECT:.+]] = arith.select %[[IS_NAN]], %[[CF64NAN]], %[[BITS]] : i64
// CHECK-NEXT:    %[[RESULT:.+]] = arith.bitcast %[[SELECT]] : i64 to f64
// CHECK-NEXT:    return %[[RESULT]] : f64

// -----

func.func @extf_f8E8M0FNU_to_f128(%arg0 : f8E8M0FNU) -> f128 {
    %0 = arith.extf %arg0 : f8E8M0FNU to f128
    return %0 : f128
}

// A wider destination extends those f64 bits exactly.
// CHECK-LABEL: func.func @extf_f8E8M0FNU_to_f128(
// CHECK-SAME:      %[[ARG0:.+]]: f8E8M0FNU) -> f128
// CHECK-NEXT:    %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : f8E8M0FNU to i8
// CHECK-NEXT:    %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i64
// CHECK-NEXT:    %[[C896:.+]] = arith.constant 896 : i64
// CHECK-NEXT:    %[[EXP:.+]] = arith.addi %[[EXTUI]], %[[C896]] : i64
// CHECK-NEXT:    %[[C52:.+]] = arith.constant 52 : i64
// CHECK-NEXT:    %[[BITS:.+]] = arith.shli %[[EXP]], %[[C52]] : i64
// CHECK-NEXT:    %[[CF8NAN:.+]] = arith.constant -1 : i8
// CHECK-NEXT:    %[[CF64NAN:.+]] = arith.constant 9221120237041090560 : i64
// CHECK-NEXT:    %[[IS_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : i8
// CHECK-NEXT:    %[[SELECT:.+]] = arith.select %[[IS_NAN]], %[[CF64NAN]], %[[BITS]] : i64
// CHECK-NEXT:    %[[F64:.+]] = arith.bitcast %[[SELECT]] : i64 to f64
// CHECK-NEXT:    %[[RESULT:.+]] = arith.extf %[[F64]] : f64 to f128
// CHECK-NEXT:    return %[[RESULT]] : f128

// -----

func.func @extf_f8E8M0FNU_to_f64_no_nan(%arg0 : f8E8M0FNU) -> f64 {
    %0 = arith.extf %arg0 fastmath<nnan> : f8E8M0FNU to f64
    return %0 : f64
}

// Without the NaN select, 0xFF gives (255 + 896) << 52 = 2^128.
// CHECK-LABEL: func.func @extf_f8E8M0FNU_to_f64_no_nan(
// CHECK-SAME:      %[[ARG0:.+]]: f8E8M0FNU) -> f64
// CHECK-NEXT:    %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : f8E8M0FNU to i8
// CHECK-NEXT:    %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i64
// CHECK-NEXT:    %[[C896:.+]] = arith.constant 896 : i64
// CHECK-NEXT:    %[[EXP:.+]] = arith.addi %[[EXTUI]], %[[C896]] : i64
// CHECK-NEXT:    %[[C52:.+]] = arith.constant 52 : i64
// CHECK-NEXT:    %[[BITS:.+]] = arith.shli %[[EXP]], %[[C52]] : i64
// CHECK-NEXT:    %[[RESULT:.+]] = arith.bitcast %[[BITS]] : i64 to f64
// CHECK-NEXT:    return %[[RESULT]] : f64

// -----

func.func @extf_vector_f8E8M0FNU_to_f32(%arg0 : vector<4xf8E8M0FNU>) -> vector<4xf32> {
    %0 = arith.extf %arg0 : vector<4xf8E8M0FNU> to vector<4xf32>
    return %0 : vector<4xf32>
}

// CHECK-LABEL: @extf_vector_f8E8M0FNU_to_f32
// CHECK-NOT: arith.extf

// -----

func.func @extf_vector_f8E8M0FNU_to_f16(%arg0 : vector<4xf8E8M0FNU>) -> vector<4xf16> {
    %0 = arith.extf %arg0 : vector<4xf8E8M0FNU> to vector<4xf16>
    return %0 : vector<4xf16>
}

// CHECK-LABEL: @extf_vector_f8E8M0FNU_to_f16
// CHECK-NOT: arith.extf

// -----

func.func @extf_vector_f8E8M0FNU_to_bf16(%arg0 : vector<4xf8E8M0FNU>) -> vector<4xbf16> {
    %0 = arith.extf %arg0 : vector<4xf8E8M0FNU> to vector<4xbf16>
    return %0 : vector<4xbf16>
}

// CHECK-LABEL: func.func @extf_vector_f8E8M0FNU_to_bf16(
// CHECK-SAME:      %[[ARG0:.+]]: vector<4xf8E8M0FNU>) -> vector<4xbf16>
// CHECK-NEXT:    %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : vector<4xf8E8M0FNU> to vector<4xi8>
// CHECK-NEXT:    %[[C23:.+]] = arith.constant dense<23> : vector<4xi32>
// CHECK-NEXT:    %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : vector<4xi8> to vector<4xi32>
// CHECK-NEXT:    %[[SHLI:.+]] = arith.shli %[[EXTUI]], %[[C23]] : vector<4xi32>
// CHECK-NEXT:    %[[CF8MIN:.+]] = arith.constant dense<0> : vector<4xi8>
// CHECK-NEXT:    %[[CF32MIN:.+]] = arith.constant dense<4194304> : vector<4xi32>
// CHECK-NEXT:    %[[IS_MIN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8MIN]] : vector<4xi8>
// CHECK-NEXT:    %[[SELECT_MIN:.+]] = arith.select %[[IS_MIN]], %[[CF32MIN]], %[[SHLI]] : vector<4xi1>, vector<4xi32>
// CHECK-NEXT:    %[[CF8NAN:.+]] = arith.constant dense<-1> : vector<4xi8>
// CHECK-NEXT:    %[[CF32NAN:.+]] = arith.constant dense<2143289344> : vector<4xi32>
// CHECK-NEXT:    %[[IS_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : vector<4xi8>
// CHECK-NEXT:    %[[SELECT_NAN:.+]] = arith.select %[[IS_NAN]], %[[CF32NAN]], %[[SELECT_MIN]] : vector<4xi1>, vector<4xi32>
// CHECK-NEXT:    %[[C16:.+]] = arith.constant dense<16> : vector<4xi32>
// CHECK-NEXT:    %[[HIGH:.+]] = arith.shrui %[[SELECT_NAN]], %[[C16]] : vector<4xi32>
// CHECK-NEXT:    %[[BITS:.+]] = arith.trunci %[[HIGH]] : vector<4xi32> to vector<4xi16>
// CHECK-NEXT:    %[[RESULT:.+]] = arith.bitcast %[[BITS]] : vector<4xi16> to vector<4xbf16>
// CHECK-NEXT:    return %[[RESULT]] : vector<4xbf16>

// -----

func.func @extf_vector_f8E8M0FNU_to_f64(%arg0 : vector<4xf8E8M0FNU>) -> vector<4xf64> {
    %0 = arith.extf %arg0 : vector<4xf8E8M0FNU> to vector<4xf64>
    return %0 : vector<4xf64>
}

// CHECK-LABEL: func.func @extf_vector_f8E8M0FNU_to_f64(
// CHECK-SAME:      %[[ARG0:.+]]: vector<4xf8E8M0FNU>) -> vector<4xf64>
// CHECK-NEXT:    %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : vector<4xf8E8M0FNU> to vector<4xi8>
// CHECK-NEXT:    %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : vector<4xi8> to vector<4xi64>
// CHECK-NEXT:    %[[C896:.+]] = arith.constant dense<896> : vector<4xi64>
// CHECK-NEXT:    %[[EXP:.+]] = arith.addi %[[EXTUI]], %[[C896]] : vector<4xi64>
// CHECK-NEXT:    %[[C52:.+]] = arith.constant dense<52> : vector<4xi64>
// CHECK-NEXT:    %[[BITS:.+]] = arith.shli %[[EXP]], %[[C52]] : vector<4xi64>
// CHECK-NEXT:    %[[CF8NAN:.+]] = arith.constant dense<-1> : vector<4xi8>
// CHECK-NEXT:    %[[CF64NAN:.+]] = arith.constant dense<9221120237041090560> : vector<4xi64>
// CHECK-NEXT:    %[[IS_NAN:.+]] = arith.cmpi eq, %[[BITCAST]], %[[CF8NAN]] : vector<4xi8>
// CHECK-NEXT:    %[[SELECT:.+]] = arith.select %[[IS_NAN]], %[[CF64NAN]], %[[BITS]] : vector<4xi1>, vector<4xi64>
// CHECK-NEXT:    %[[RESULT:.+]] = arith.bitcast %[[SELECT]] : vector<4xi64> to vector<4xf64>
// CHECK-NEXT:    return %[[RESULT]] : vector<4xf64>

// -----

func.func @scaling_extf_to_f32(%arg0: f4E2M1FN, %arg1 : f8E8M0FNU) -> f32 {
    %0 = arith.scaling_extf %arg0, %arg1 : f4E2M1FN, f8E8M0FNU to f32
    return %0 : f32 
}

// SCHECK-LABEL: @scaling_extf_to_f32
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %arg1 : f8E8M0FNU to f32
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 : f4E2M1FN to f32
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] : f32
// SCHECK: return %[[RESULT]]

// -----

func.func @scaling_extf_to_f32_using_f16_scales(%arg0: f4E2M1FN, %arg1 : f16) -> f32 {
    %0 = arith.scaling_extf %arg0, %arg1 : f4E2M1FN, f16 to f32
    return %0 : f32 
}

// SCHECK-LABEL: @scaling_extf_to_f32_using_f16_scales
// SCHECK: %[[TRUNCF_SCALE:.+]] = arith.truncf %arg1 : f16 to f8E8M0FNU
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %[[TRUNCF_SCALE]] : f8E8M0FNU to f32
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 : f4E2M1FN to f32
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] : f32
// SCHECK: return %[[RESULT]]

// -----

func.func @invalid_scaling_extf_to_f32(%arg0: f4E2M1FN, %arg1 : f8E5M2FNUZ) -> f32 {
    // expected-error@+1 {{failed to legalize operation 'arith.scaling_extf' that was explicitly marked illegal}}
    %0 = arith.scaling_extf %arg0, %arg1 : f4E2M1FN, f8E5M2FNUZ to f32
    return %0 : f32
}

// -----

func.func @scaling_extf_vector_to_f32(%arg0: vector<4xf4E2M1FN>, %arg1 : vector<4xf8E8M0FNU>) -> vector<4xf32> {
    %0 = arith.scaling_extf %arg0, %arg1 : vector<4xf4E2M1FN>, vector<4xf8E8M0FNU> to vector<4xf32>
    return %0 : vector<4xf32>
}

// SCHECK-LABEL: @scaling_extf_vector_to_f32
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %arg1 : vector<4xf8E8M0FNU> to vector<4xf32>
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 : vector<4xf4E2M1FN> to vector<4xf32>
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] : vector<4xf32> 
// SCHECK: return %[[RESULT]]

// -----

func.func @scaling_extf_vector_to_f16(%arg0: vector<4xf4E2M1FN>, %arg1 : vector<4xf8E8M0FNU>) -> vector<4xf16> {
    %0 = arith.scaling_extf %arg0, %arg1 : vector<4xf4E2M1FN>, vector<4xf8E8M0FNU> to vector<4xf16>
    return %0 : vector<4xf16>
}

// SCHECK-LABEL: @scaling_extf_vector_to_f16
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %arg1 : vector<4xf8E8M0FNU> to vector<4xf16>
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 : vector<4xf4E2M1FN> to vector<4xf16>
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] : vector<4xf16> 
// SCHECK: return %[[RESULT]]

// -----

func.func @scaling_extf_vector_to_bf16(%arg0: vector<4xf4E2M1FN>, %arg1 : vector<4xf8E8M0FNU>) -> vector<4xbf16> {
    %0 = arith.scaling_extf %arg0, %arg1 : vector<4xf4E2M1FN>, vector<4xf8E8M0FNU> to vector<4xbf16>
    return %0 : vector<4xbf16>
}

// SCHECK-LABEL: @scaling_extf_vector_to_bf16
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %arg1 : vector<4xf8E8M0FNU> to vector<4xbf16>
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 : vector<4xf4E2M1FN> to vector<4xbf16>
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] : vector<4xbf16> 
// SCHECK: return %[[RESULT]]

// -----

func.func @scaling_extf_vector_to_f32_using_f16_scales(%arg0: vector<4xf4E2M1FN>, %arg1 : vector<4xf16>) -> vector<4xf32> {
    %0 = arith.scaling_extf %arg0, %arg1 : vector<4xf4E2M1FN>, vector<4xf16> to vector<4xf32>
    return %0 : vector<4xf32>
}

// SCHECK-LABEL: @scaling_extf_vector_to_f32_using_f16_scales
// SCHECK: %[[TRUNCF_SCALE:.+]] = arith.truncf %arg1 : vector<4xf16> to vector<4xf8E8M0FNU>
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %[[TRUNCF_SCALE]] : vector<4xf8E8M0FNU> to vector<4xf32>
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 : vector<4xf4E2M1FN> to vector<4xf32>
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] : vector<4xf32>
// SCHECK: return %[[RESULT]]

// -----

func.func @scaling_extf_vector_to_f32_using_f16_scales_fastmath(%arg0: vector<4xf4E2M1FN>, %arg1 : vector<4xf16>) -> vector<4xf32> {
    %0 = arith.scaling_extf %arg0, %arg1 fastmath<fast> : vector<4xf4E2M1FN>, vector<4xf16> to vector<4xf32>
    return %0 : vector<4xf32>
}

// SCHECK-LABEL: @scaling_extf_vector_to_f32_using_f16_scales_fastmath
// SCHECK: %[[TRUNCF_SCALE:.+]] = arith.truncf %arg1 fastmath<fast> : vector<4xf16> to vector<4xf8E8M0FNU>
// SCHECK: %[[EXT_SCALE:.+]] = arith.extf %[[TRUNCF_SCALE]] fastmath<fast> : vector<4xf8E8M0FNU> to vector<4xf32>
// SCHECK: %[[EXT_INPUT:.+]] = arith.extf %arg0 fastmath<fast> : vector<4xf4E2M1FN> to vector<4xf32>
// SCHECK: %[[RESULT:.+]] = arith.mulf %[[EXT_INPUT]], %[[EXT_SCALE]] fastmath<fast> : vector<4xf32>
// SCHECK: return %[[RESULT]]

// -----

func.func @maxsi(%a: i32, %b: i32) -> i32 {
  %result = arith.maxsi %a, %b : i32
  return %result : i32
}
// CHECK-LABEL: func @maxsi
// CHECK-SAME: %[[LHS:.*]]: i32, %[[RHS:.*]]: i32
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpi sgt, %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: return %[[RESULT]] : i32

// -----

func.func @minsi(%a: i32, %b: i32) -> i32 {
  %result = arith.minsi %a, %b : i32
  return %result : i32
}
// CHECK-LABEL: func @minsi
// CHECK-SAME: %[[LHS:.*]]: i32, %[[RHS:.*]]: i32
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpi slt, %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: return %[[RESULT]] : i32

// -----

func.func @maxui(%a: i32, %b: i32) -> i32 {
  %result = arith.maxui %a, %b : i32
  return %result : i32
}
// CHECK-LABEL: func @maxui
// CHECK-SAME: %[[LHS:.*]]: i32, %[[RHS:.*]]: i32
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpi ugt, %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: return %[[RESULT]] : i32

// -----

func.func @minui(%a: i32, %b: i32) -> i32 {
  %result = arith.minui %a, %b : i32
  return %result : i32
}
// CHECK-LABEL: func @minui
// CHECK-SAME: %[[LHS:.*]]: i32, %[[RHS:.*]]: i32
// CHECK-NEXT: %[[CMP:.*]] = arith.cmpi ult, %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: %[[RESULT:.*]] = arith.select %[[CMP]], %[[LHS]], %[[RHS]] : i32
// CHECK-NEXT: return %[[RESULT]] : i32

// -----

func.func @truncf_f32_to_f4E2M1FN(%arg0 : f32) -> f4E2M1FN {
    %0 = arith.truncf %arg0 : f32 to f4E2M1FN
    return %0 : f4E2M1FN
}

// CHECK-LABEL: @truncf_f32_to_f4E2M1FN
// CHECK-NOT: arith.truncf

// -----

func.func @truncf_vector_f32_to_f4E2M1FN(%arg0 : vector<4xf32>) -> vector<4xf4E2M1FN> {
    %0 = arith.truncf %arg0 : vector<4xf32> to vector<4xf4E2M1FN>
    return %0 : vector<4xf4E2M1FN>
}

// CHECK-LABEL: @truncf_vector_f32_to_f4E2M1FN
// CHECK-NOT: arith.truncf

// -----

// Ties round to even, and the sign is kept for values that round to zero or to
// the subnormal 0.5. The inputs are 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, their
// negations, -0.0, -0.375 and 0.375, given as bits so that arith.truncf itself is
// not folded.
func.func @truncf_f4E2M1FN_rounding() -> vector<17xi4> {
    %bits = arith.constant dense<[
      0x3E800000, 0x3F400000, 0x3FA00000, 0x3FE00000, 0x40200000, 0x40600000, 0x40A00000,
      0xBE800000, 0xBF400000, 0xBFA00000, 0xBFE00000, 0xC0200000, 0xC0600000, 0xC0A00000,
      0x80000000, 0xBEC00000, 0x3EC00000]> : vector<17xi32>
    %in = arith.bitcast %bits : vector<17xi32> to vector<17xf32>
    %0 = arith.truncf %in : vector<17xf32> to vector<17xf4E2M1FN>
    %1 = arith.bitcast %0 : vector<17xf4E2M1FN> to vector<17xi4>
    return %1 : vector<17xi4>
}

// CANON-LABEL: @truncf_f4E2M1FN_rounding
// CANON: arith.constant dense<[0, 2, 2, 4, 4, 6, 6, -8, -6, -6, -4, -4, -2, -2, -8, -7, 1]> : vector<17xi4>

// -----

func.func @extf_f4E2M1FN_to_f32(%arg0 : f4E2M1FN) -> f32 {
    %0 = arith.extf %arg0 : f4E2M1FN to f32
    return %0 : f32
}

// CHECK-LABEL: @extf_f4E2M1FN_to_f32
// CHECK-NOT: arith.extf

// -----

func.func @extf_vector_f4E2M1FN_to_f32(%arg0 : vector<4xf4E2M1FN>) -> vector<4xf32> {
    %0 = arith.extf %arg0 : vector<4xf4E2M1FN> to vector<4xf32>
    return %0 : vector<4xf32>
}

// CHECK-LABEL: @extf_vector_f4E2M1FN_to_f32
// CHECK-NOT: arith.extf

// -----

func.func @extf_f8E5M2_to_f32(%arg0 : f8E5M2) -> f32 {
    %0 = arith.extf %arg0 : f8E5M2 to f32
    return %0 : f32
}

// CHECK-LABEL: @extf_f8E5M2_to_f32
// CHECK-SAME: %[[ARG0:.+]]: f8E5M2
// CHECK: %[[BITCAST:.+]] = arith.bitcast %[[ARG0]] : f8E5M2 to i8
// CHECK: %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i16
// CHECK: %[[C8:.+]] = arith.constant 8 : i16
// CHECK: %[[SHL:.+]] = arith.shli %[[EXTUI]], %[[C8]] : i16
// CHECK: %[[F16:.+]] = arith.bitcast %[[SHL]] : i16 to f16
// CHECK: %[[RESULT:.+]] = arith.extf %[[F16]] : f16 to f32
// CHECK: return %[[RESULT]]

// -----

// The F16 result matches the F8E5M2 pivot type, so no trailing extf/truncf is
// emitted.
func.func @extf_f8E5M2_to_f16(%arg0 : f8E5M2) -> f16 {
    %0 = arith.extf %arg0 : f8E5M2 to f16
    return %0 : f16
}

// CHECK-LABEL: @extf_f8E5M2_to_f16
// CHECK: %[[BITCAST:.+]] = arith.bitcast %arg0 : f8E5M2 to i8
// CHECK: %[[EXTUI:.+]] = arith.extui %[[BITCAST]] : i8 to i16
// CHECK: %[[C8:.+]] = arith.constant 8 : i16
// CHECK: %[[SHL:.+]] = arith.shli %[[EXTUI]], %[[C8]] : i16
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[SHL]] : i16 to f16
// CHECK-NOT: arith.extf
// CHECK: return %[[RESULT]]

// -----

func.func @extf_vector_f8E5M2_to_f32(%arg0 : vector<4xf8E5M2>) -> vector<4xf32> {
    %0 = arith.extf %arg0 : vector<4xf8E5M2> to vector<4xf32>
    return %0 : vector<4xf32>
}

// CHECK-LABEL: @extf_vector_f8E5M2_to_f32
// CHECK: arith.bitcast %arg0 : vector<4xf8E5M2> to vector<4xi8>
// CHECK: arith.extf %{{.+}} : vector<4xf16> to vector<4xf32>
// CHECK: return

// -----

func.func @truncf_f32_to_f8E5M2(%arg0 : f32) -> f8E5M2 {
    %0 = arith.truncf %arg0 : f32 to f8E5M2
    return %0 : f8E5M2
}

// CHECK-LABEL: @truncf_f32_to_f8E5M2
// CHECK: %[[H16:.+]] = arith.truncf %arg0 : f32 to f16
// CHECK: %[[ISNAN:.+]] = arith.cmpf une, %[[H16]], %[[H16]] : f16
// CHECK: %[[BITS:.+]] = arith.bitcast %[[H16]] : f16 to i16
// CHECK: %[[C7F:.+]] = arith.constant 127 : i16
// CHECK: %[[C8:.+]] = arith.constant 8 : i16
// CHECK: %[[C1:.+]] = arith.constant 1 : i16
// CHECK: %[[SHR:.+]] = arith.shrui %[[BITS]], %[[C8]] : i16
// CHECK: %[[BIT8:.+]] = arith.andi %[[SHR]], %[[C1]] : i16
// CHECK: %[[BIAS:.+]] = arith.addi %[[BIT8]], %[[C7F]] : i16
// CHECK: %[[BIASED:.+]] = arith.addi %[[BITS]], %[[BIAS]] : i16
// CHECK: %[[BSHIFT:.+]] = arith.shrui %[[BIASED]], %[[C8]] : i16
// CHECK: %[[NORMAL:.+]] = arith.trunci %[[BSHIFT]] : i16 to i8
// CHECK: %[[CNAN:.+]] = arith.constant 126 : i8
// CHECK: %[[SEL:.+]] = arith.select %[[ISNAN]], %[[CNAN]], %[[NORMAL]] : i8
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[SEL]] : i8 to f8E5M2
// CHECK: return %[[RESULT]]

// -----

// The F16 operand matches the F8E5M2 pivot type, so no leading truncf to F16 is
// emitted.
func.func @truncf_f16_to_f8E5M2(%arg0 : f16) -> f8E5M2 {
    %0 = arith.truncf %arg0 : f16 to f8E5M2
    return %0 : f8E5M2
}

// CHECK-LABEL: @truncf_f16_to_f8E5M2
// CHECK-NOT: arith.truncf
// CHECK: %[[ISNAN:.+]] = arith.cmpf une, %arg0, %arg0 : f16
// CHECK: %[[BITS:.+]] = arith.bitcast %arg0 : f16 to i16
// CHECK: %[[RESULT:.+]] = arith.bitcast %{{.+}} : i8 to f8E5M2
// CHECK: return %[[RESULT]]

// -----

func.func @truncf_vector_f32_to_f8E5M2(%arg0 : vector<4xf32>) -> vector<4xf8E5M2> {
    %0 = arith.truncf %arg0 : vector<4xf32> to vector<4xf8E5M2>
    return %0 : vector<4xf8E5M2>
}

// CHECK-LABEL: @truncf_vector_f32_to_f8E5M2
// CHECK: arith.truncf %arg0 : vector<4xf32> to vector<4xf16>
// CHECK: arith.bitcast %{{.+}} : vector<4xi8> to vector<4xf8E5M2>
// CHECK: return

// -----

func.func @extf_f8E4M3FN_to_f32(%arg0 : f8E4M3FN) -> f32 {
    %0 = arith.extf %arg0 : f8E4M3FN to f32
    return %0 : f32
}

// CHECK-LABEL: @extf_f8E4M3FN_to_f32
// CHECK: %[[BITS:.+]] = arith.bitcast %arg0 : f8E4M3FN to i8
// CHECK: %[[C7F:.+]] = arith.constant 127 : i8
// CHECK: %[[MAG8:.+]] = arith.andi %[[BITS]], %[[C7F]] : i8
// CHECK: %[[MAG16:.+]] = arith.extui %[[MAG8]] : i8 to i16
// CHECK: %[[C7:.+]] = arith.constant 7 : i16
// CHECK: %[[G16BITS:.+]] = arith.shli %[[MAG16]], %[[C7]] : i16
// CHECK: %[[G16:.+]] = arith.bitcast %[[G16BITS]] : i16 to f16
// CHECK: %[[GF32:.+]] = arith.extf %[[G16]] : f16 to f32
// CHECK: %[[C256:.+]] = arith.constant 2.560000e+02 : f32
// CHECK: %[[MAGF32:.+]] = arith.mulf %[[GF32]], %[[C256]] : f32
// CHECK: %[[MAGI32:.+]] = arith.bitcast %[[MAGF32]] : f32 to i32
// CHECK: %[[C80:.+]] = arith.constant -128 : i8
// CHECK: %[[SIGN8:.+]] = arith.andi %[[BITS]], %[[C80]] : i8
// CHECK: %[[SIGN32:.+]] = arith.extui %[[SIGN8]] : i8 to i32
// CHECK: %[[C24:.+]] = arith.constant 24 : i32
// CHECK: %[[SIGNBIT:.+]] = arith.shli %[[SIGN32]], %[[C24]] : i32
// CHECK: %[[SIGNED:.+]] = arith.ori %[[MAGI32]], %[[SIGNBIT]] : i32
// CHECK: %[[SIGNEDF32:.+]] = arith.bitcast %[[SIGNED]] : i32 to f32
// CHECK: %[[ISNAN:.+]] = arith.cmpi eq, %[[MAG8]], %[[C7F]] : i8
// CHECK: %[[CNAN:.+]] = arith.constant 2143289344 : i32
// CHECK: %[[NANSIGNED:.+]] = arith.ori %[[CNAN]], %[[SIGNBIT]] : i32
// CHECK: %[[NANF32:.+]] = arith.bitcast %[[NANSIGNED]] : i32 to f32
// CHECK: %[[RESULT:.+]] = arith.select %[[ISNAN]], %[[NANF32]], %[[SIGNEDF32]] : f32
// CHECK: return %[[RESULT]]

// -----

// The F16 result is narrower than the F32 pivot, so a trailing truncf to F16 is
// emitted.
func.func @extf_f8E4M3FN_to_f16(%arg0 : f8E4M3FN) -> f16 {
    %0 = arith.extf %arg0 : f8E4M3FN to f16
    return %0 : f16
}

// CHECK-LABEL: @extf_f8E4M3FN_to_f16
// CHECK: %[[BITS:.+]] = arith.bitcast %arg0 : f8E4M3FN to i8
// CHECK: %[[SEL:.+]] = arith.select %{{.+}}, %{{.+}}, %{{.+}} : f32
// CHECK: %[[RESULT:.+]] = arith.truncf %[[SEL]] : f32 to f16
// CHECK: return %[[RESULT]]

// -----

func.func @extf_vector_f8E4M3FN_to_f32(%arg0 : vector<4xf8E4M3FN>) -> vector<4xf32> {
    %0 = arith.extf %arg0 : vector<4xf8E4M3FN> to vector<4xf32>
    return %0 : vector<4xf32>
}

// CHECK-LABEL: @extf_vector_f8E4M3FN_to_f32
// CHECK: arith.bitcast %arg0 : vector<4xf8E4M3FN> to vector<4xi8>
// CHECK: arith.mulf
// CHECK: return

// -----

func.func @truncf_f32_to_f8E4M3FN(%arg0 : f32) -> f8E4M3FN {
    %0 = arith.truncf %arg0 : f32 to f8E4M3FN
    return %0 : f8E4M3FN
}

// CHECK-LABEL: @truncf_f32_to_f8E4M3FN
// CHECK: %[[ISNAN:.+]] = arith.cmpf une, %arg0, %arg0 : f32
// CHECK: %[[BITS:.+]] = arith.bitcast %arg0 : f32 to i32
// CHECK: %[[CSIGN:.+]] = arith.constant -2147483648 : i32
// CHECK: %[[CABS:.+]] = arith.constant 2147483647 : i32
// CHECK: %[[SIGNBITS:.+]] = arith.andi %[[BITS]], %[[CSIGN]] : i32
// CHECK: %[[ABSBITS:.+]] = arith.andi %[[BITS]], %[[CABS]] : i32
// CHECK: %[[ABSF32:.+]] = arith.bitcast %[[ABSBITS]] : i32 to f32
// F8E4M3FN has no infinity, so an overflowing/infinite magnitude maps to NaN.
// CHECK: %[[COVF:.+]] = arith.constant 4.640000e+02 : f32
// CHECK: %[[ISOVF:.+]] = arith.cmpf ogt, %[[ABSF32]], %[[COVF]] : f32
// CHECK: %[[CMAX:.+]] = arith.constant 4.480000e+02 : f32
// The clamp to the maximum magnitude is emitted as arith.minnumf, which the
// include-min-max-f flag further lowers to cmpf/select.
// CHECK: %[[LT:.+]] = arith.cmpf ult, %[[ABSF32]], %[[CMAX]] : f32
// CHECK: %[[MIN:.+]] = arith.select %[[LT]], %[[ABSF32]], %[[CMAX]] : f32
// CHECK: %[[UNO:.+]] = arith.cmpf uno, %[[ABSF32]], %[[ABSF32]] : f32
// CHECK: %[[CLAMPED:.+]] = arith.select %[[UNO]], %[[CMAX]], %[[MIN]] : f32
// CHECK: %[[CINV:.+]] = arith.constant 3.906250e-03 : f32
// CHECK: %[[SCALED:.+]] = arith.mulf %[[CLAMPED]], %[[CINV]] : f32
// CHECK: %[[H16:.+]] = arith.truncf %[[SCALED]] : f32 to f16
// CHECK: %[[H16BITS:.+]] = arith.bitcast %[[H16]] : f16 to i16
// CHECK: %[[C3F:.+]] = arith.constant 63 : i16
// CHECK: %[[C7:.+]] = arith.constant 7 : i16
// CHECK: %[[C1:.+]] = arith.constant 1 : i16
// CHECK: %[[SHR:.+]] = arith.shrui %[[H16BITS]], %[[C7]] : i16
// CHECK: %[[BIT7:.+]] = arith.andi %[[SHR]], %[[C1]] : i16
// CHECK: %[[BIAS:.+]] = arith.addi %[[BIT7]], %[[C3F]] : i16
// CHECK: %[[BIASED:.+]] = arith.addi %[[H16BITS]], %[[BIAS]] : i16
// CHECK: %[[SHIFTED:.+]] = arith.shrui %[[BIASED]], %[[C7]] : i16
// CHECK: %[[MAG8:.+]] = arith.trunci %[[SHIFTED]] : i16 to i8
// CHECK: %[[C7F8:.+]] = arith.constant 127 : i8
// CHECK: %[[MAGMASK:.+]] = arith.andi %[[MAG8]], %[[C7F8]] : i8
// CHECK: %[[C24:.+]] = arith.constant 24 : i32
// CHECK: %[[SIGNSHR:.+]] = arith.shrui %[[SIGNBITS]], %[[C24]] : i32
// CHECK: %[[SIGN8:.+]] = arith.trunci %[[SIGNSHR]] : i32 to i8
// CHECK: %[[RES8:.+]] = arith.ori %[[MAGMASK]], %[[SIGN8]] : i8
// CHECK: %[[NANOVF:.+]] = arith.ori %[[ISNAN]], %[[ISOVF]] : i1
// CHECK: %[[CNAN:.+]] = arith.constant 127 : i8
// CHECK: %[[RES:.+]] = arith.select %[[NANOVF]], %[[CNAN]], %[[RES8]] : i8
// CHECK: %[[RESULT:.+]] = arith.bitcast %[[RES]] : i8 to f8E4M3FN
// CHECK: return %[[RESULT]]

// -----

func.func @truncf_vector_f32_to_f8E4M3FN(%arg0 : vector<4xf32>) -> vector<4xf8E4M3FN> {
    %0 = arith.truncf %arg0 : vector<4xf32> to vector<4xf8E4M3FN>
    return %0 : vector<4xf8E4M3FN>
}

// CHECK-LABEL: @truncf_vector_f32_to_f8E4M3FN
// CHECK: arith.constant dense<4.480000e+02> : vector<4xf32>
// CHECK: arith.bitcast %{{.+}} : vector<4xi8> to vector<4xf8E4M3FN>
// CHECK: return
