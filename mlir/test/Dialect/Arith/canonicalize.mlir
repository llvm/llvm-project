// RUN: mlir-opt %s -canonicalize="test-convergence" --split-input-file | FileCheck %s

// CHECK-LABEL: @select_same_val
//       CHECK:   return %arg1
func.func @select_same_val(%arg0: i1, %arg1: i64) -> i64 {
  %0 = arith.select %arg0, %arg1, %arg1 : i64
  return %0 : i64
}

// CHECK-LABEL: @select_cmp_eq_select
//       CHECK:   return %arg1
func.func @select_cmp_eq_select(%arg0: i64, %arg1: i64) -> i64 {
  %0 = arith.cmpi eq, %arg0, %arg1 : i64
  %1 = arith.select %0, %arg0, %arg1 : i64
  return %1 : i64
}

// CHECK-LABEL: @select_cmp_ne_select
//       CHECK:   return %arg0
func.func @select_cmp_ne_select(%arg0: i64, %arg1: i64) -> i64 {
  %0 = arith.cmpi ne, %arg0, %arg1 : i64
  %1 = arith.select %0, %arg0, %arg1 : i64
  return %1 : i64
}

// CHECK-LABEL: @select_cmp_signed_min_max
//  CHECK-SAME:   (%[[ARG0:.+]]: i64, %[[ARG1:.+]]: i64)
//  CHECK-DAG:    %[[MIN0:.+]] = arith.minsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MIN1:.+]] = arith.minsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MIN2:.+]] = arith.minsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MIN3:.+]] = arith.minsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX0:.+]] = arith.maxsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX1:.+]] = arith.maxsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX2:.+]] = arith.maxsi %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX3:.+]] = arith.maxsi %[[ARG0]], %[[ARG1]] : i64
//      CHECK:    return %[[MIN0]], %[[MIN1]], %[[MIN2]], %[[MIN3]], %[[MAX0]], %[[MAX1]], %[[MAX2]], %[[MAX3]]
func.func @select_cmp_signed_min_max(%arg0: i64, %arg1: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
  %slt = arith.cmpi slt, %arg0, %arg1 : i64
  %sle = arith.cmpi sle, %arg0, %arg1 : i64
  %sgt = arith.cmpi sgt, %arg0, %arg1 : i64
  %sge = arith.cmpi sge, %arg0, %arg1 : i64
  %min0 = arith.select %slt, %arg0, %arg1 : i64
  %min1 = arith.select %sle, %arg0, %arg1 : i64
  %min2 = arith.select %sgt, %arg1, %arg0 : i64
  %min3 = arith.select %sge, %arg1, %arg0 : i64
  %max0 = arith.select %slt, %arg1, %arg0 : i64
  %max1 = arith.select %sle, %arg1, %arg0 : i64
  %max2 = arith.select %sgt, %arg0, %arg1 : i64
  %max3 = arith.select %sge, %arg0, %arg1 : i64
  return %min0, %min1, %min2, %min3, %max0, %max1, %max2, %max3 : i64, i64, i64, i64, i64, i64, i64, i64
}

// CHECK-LABEL: @select_cmp_unsigned_min_max
//  CHECK-SAME:   (%[[ARG0:.+]]: i64, %[[ARG1:.+]]: i64)
//  CHECK-DAG:    %[[MIN0:.+]] = arith.minui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MIN1:.+]] = arith.minui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MIN2:.+]] = arith.minui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MIN3:.+]] = arith.minui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX0:.+]] = arith.maxui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX1:.+]] = arith.maxui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX2:.+]] = arith.maxui %[[ARG0]], %[[ARG1]] : i64
//  CHECK-DAG:    %[[MAX3:.+]] = arith.maxui %[[ARG0]], %[[ARG1]] : i64
//      CHECK:    return %[[MIN0]], %[[MIN1]], %[[MIN2]], %[[MIN3]], %[[MAX0]], %[[MAX1]], %[[MAX2]], %[[MAX3]]
func.func @select_cmp_unsigned_min_max(%arg0: i64, %arg1: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
  %ult = arith.cmpi ult, %arg0, %arg1 : i64
  %ule = arith.cmpi ule, %arg0, %arg1 : i64
  %ugt = arith.cmpi ugt, %arg0, %arg1 : i64
  %uge = arith.cmpi uge, %arg0, %arg1 : i64
  %min0 = arith.select %ult, %arg0, %arg1 : i64
  %min1 = arith.select %ule, %arg0, %arg1 : i64
  %min2 = arith.select %ugt, %arg1, %arg0 : i64
  %min3 = arith.select %uge, %arg1, %arg0 : i64
  %max0 = arith.select %ult, %arg1, %arg0 : i64
  %max1 = arith.select %ule, %arg1, %arg0 : i64
  %max2 = arith.select %ugt, %arg0, %arg1 : i64
  %max3 = arith.select %uge, %arg0, %arg1 : i64
  return %min0, %min1, %min2, %min3, %max0, %max1, %max2, %max3 : i64, i64, i64, i64, i64, i64, i64, i64
}

// CHECK-LABEL: @select_cmp_min_max_index_vector
//  CHECK-SAME:   (%[[IDX0:.+]]: index, %[[IDX1:.+]]: index, %[[VEC0:.+]]: vector<4xi32>, %[[VEC1:.+]]: vector<4xi32>)
//  CHECK-DAG:    %[[IDX:.+]] = arith.minsi %[[IDX0]], %[[IDX1]] : index
//  CHECK-DAG:    %[[VEC:.+]] = arith.maxui %[[VEC0]], %[[VEC1]] : vector<4xi32>
//      CHECK:    return %[[IDX]], %[[VEC]]
func.func @select_cmp_min_max_index_vector(%arg0: index, %arg1: index, %arg2: vector<4xi32>, %arg3: vector<4xi32>) -> (index, vector<4xi32>) {
  %cmp0 = arith.cmpi sle, %arg0, %arg1 : index
  %res0 = arith.select %cmp0, %arg0, %arg1 : index
  %cmp1 = arith.cmpi ult, %arg2, %arg3 : vector<4xi32>
  %res1 = arith.select %cmp1, %arg3, %arg2 : vector<4xi1>, vector<4xi32>
  return %res0, %res1 : index, vector<4xi32>
}

// CHECK-LABEL: @select_extui
//       CHECK:   %[[res:.+]] = arith.extui %arg0 : i1 to i64
//       CHECK:   return %[[res]]
func.func @select_extui(%arg0: i1) -> i64 {
  %c0_i64 = arith.constant 0 : i64
  %c1_i64 = arith.constant 1 : i64
  %res = arith.select %arg0, %c1_i64, %c0_i64 : i64
  return %res : i64
}

// CHECK-LABEL: @select_extui2
// CHECK-DAG:  %true = arith.constant true
// CHECK-DAG:  %[[xor:.+]] = arith.xori %arg0, %true : i1
// CHECK-DAG:  %[[res:.+]] = arith.extui %[[xor]] : i1 to i64
//       CHECK:   return %[[res]]
func.func @select_extui2(%arg0: i1) -> i64 {
  %c0_i64 = arith.constant 0 : i64
  %c1_i64 = arith.constant 1 : i64
  %res = arith.select %arg0, %c0_i64, %c1_i64 : i64
  return %res : i64
}

// CHECK-LABEL: @select_extui_i1
//  CHECK-NEXT:   return %arg0
func.func @select_extui_i1(%arg0: i1) -> i1 {
  %c0_i1 = arith.constant false
  %c1_i1 = arith.constant true
  %res = arith.select %arg0, %c1_i1, %c0_i1 : i1
  return %res : i1
}

// CHECK-LABEL: @select_no_fold_ui1
//       CHECK:  %[[CONST_0:.+]] = "test.constant"() <{value = 0 : i32}> : () -> ui1
//       CHECK:  %[[CONST_1:.+]] = "test.constant"() <{value = 1 : i32}> : () -> ui1
//  CHECK-NEXT:  %[[RES:.+]] = arith.select %arg0, %[[CONST_1]], %[[CONST_0]] : ui1
//  CHECK-NEXT:   return %[[RES]]
func.func @select_no_fold_ui1(%arg0: i1) -> ui1 {
  %c0_i1 = "test.constant"() {value = 0 : i32} : () -> ui1
  %c1_i1 = "test.constant"() {value = 1 : i32} : () -> ui1
  %res = arith.select %arg0, %c1_i1, %c0_i1 : ui1
  return %res : ui1
}

// CHECK-LABEL: @select_cst_false_scalar
//  CHECK-SAME:   (%[[ARG0:.+]]: i32, %[[ARG1:.+]]: i32)
//  CHECK-NEXT:   return %[[ARG1]]
func.func @select_cst_false_scalar(%arg0: i32, %arg1: i32) -> i32 {
  %false = arith.constant false
  %res = arith.select %false, %arg0, %arg1 : i32
  return %res : i32
}

// CHECK-LABEL: @select_cst_true_scalar
//  CHECK-SAME:   (%[[ARG0:.+]]: i32, %[[ARG1:.+]]: i32)
//  CHECK-NEXT:   return %[[ARG0]]
func.func @select_cst_true_scalar(%arg0: i32, %arg1: i32) -> i32 {
  %true = arith.constant true
  %res = arith.select %true, %arg0, %arg1 : i32
  return %res : i32
}

// CHECK-LABEL: @select_cst_true_splat
//       CHECK:   %[[A:.+]] = arith.constant dense<[1, 2, 3]> : vector<3xi32>
//  CHECK-NEXT:   return %[[A]]
func.func @select_cst_true_splat() -> vector<3xi32> {
  %cond = arith.constant dense<true> : vector<3xi1>
  %a = arith.constant dense<[1, 2, 3]> : vector<3xi32>
  %b = arith.constant dense<[4, 5, 6]> : vector<3xi32>
  %res = arith.select %cond, %a, %b : vector<3xi1>, vector<3xi32>
  return %res : vector<3xi32>
}

// CHECK-LABEL: @select_cst_vector_i32
//       CHECK:   %[[RES:.+]] = arith.constant dense<[1, 5, 3]> : vector<3xi32>
//  CHECK-NEXT:   return %[[RES]]
func.func @select_cst_vector_i32() -> vector<3xi32> {
  %cond = arith.constant dense<[true, false, true]> : vector<3xi1>
  %a = arith.constant dense<[1, 2, 3]> : vector<3xi32>
  %b = arith.constant dense<[4, 5, 6]> : vector<3xi32>
  %res = arith.select %cond, %a, %b : vector<3xi1>, vector<3xi32>
  return %res : vector<3xi32>
}

// CHECK-LABEL: @select_cst_vector_f32
//       CHECK:   %[[RES:.+]] = arith.constant dense<[4.000000e+00, 2.000000e+00, 6.000000e+00]> : vector<3xf32>
//  CHECK-NEXT:   return %[[RES]]
func.func @select_cst_vector_f32() -> vector<3xf32> {
  %cond = arith.constant dense<[false, true, false]> : vector<3xi1>
  %a = arith.constant dense<[1.0, 2.0, 3.0]> : vector<3xf32>
  %b = arith.constant dense<[4.0, 5.0, 6.0]> : vector<3xf32>
  %res = arith.select %cond, %a, %b : vector<3xi1>, vector<3xf32>
  return %res : vector<3xf32>
}

// CHECK-LABEL: @selToNot
//       CHECK:       %[[trueval:.+]] = arith.constant true
//       CHECK:       %[[res:.+]] = arith.xori %arg0, %[[trueval]] : i1
//       CHECK:   return %[[res]]
func.func @selToNot(%arg0: i1) -> i1 {
  %true = arith.constant true
  %false = arith.constant false
  %res = arith.select %arg0, %false, %true : i1
  return %res : i1
}

// CHECK-LABEL: @redundantSelectTrue
//       CHECK-NEXT: %[[res:.+]] = arith.select %arg0, %arg1, %arg3
//       CHECK-NEXT: return %[[res]]
func.func @redundantSelectTrue(%arg0: i1, %arg1 : i32, %arg2 : i32, %arg3 : i32) -> i32 {
  %0 = arith.select %arg0, %arg1, %arg2 : i32
  %res = arith.select %arg0, %0, %arg3 : i32
  return %res : i32
}

// CHECK-LABEL: @redundantSelectFalse
//       CHECK-NEXT: %[[res:.+]] = arith.select %arg0, %arg3, %arg2
//       CHECK-NEXT: return %[[res]]
func.func @redundantSelectFalse(%arg0: i1, %arg1 : i32, %arg2 : i32, %arg3 : i32) -> i32 {
  %0 = arith.select %arg0, %arg1, %arg2 : i32
  %res = arith.select %arg0, %arg3, %0 : i32
  return %res : i32
}

// CHECK-LABEL: @selNotCond
//       CHECK-NEXT: %[[res1:.+]] = arith.select %arg0, %arg2, %arg1
//       CHECK-NEXT: %[[res2:.+]] = arith.select %arg0, %arg4, %arg3
//       CHECK-NEXT: return %[[res1]], %[[res2]]
func.func @selNotCond(%arg0: i1, %arg1 : i32, %arg2 : i32, %arg3 : i32, %arg4 : i32) -> (i32, i32) {
  %one = arith.constant 1 : i1
  %cond1 = arith.xori %arg0, %one : i1
  %cond2 = arith.xori %one, %arg0 : i1

  %res1 = arith.select %cond1, %arg1, %arg2 : i32
  %res2 = arith.select %cond2, %arg3, %arg4 : i32
  return %res1, %res2 : i32, i32
}

// CHECK-LABEL: @cmpiI1eq
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK: return %[[ARG]]
func.func @cmpiI1eq(%arg0: i1) -> i1 {
  %one = arith.constant 1 : i1
  %res = arith.cmpi eq, %arg0, %one : i1
  return %res : i1
}

// CHECK-LABEL: @cmpiI1eqVec
//  CHECK-SAME: (%[[ARG:.*]]: vector<4xi1>)
//       CHECK: return %[[ARG]]
func.func @cmpiI1eqVec(%arg0: vector<4xi1>) -> vector<4xi1> {
  %one = arith.constant dense<1> : vector<4xi1>
  %res = arith.cmpi eq, %arg0, %one : vector<4xi1>
  return %res : vector<4xi1>
}

// CHECK-LABEL: @cmpiI1ne
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK: return %[[ARG]]
func.func @cmpiI1ne(%arg0: i1) -> i1 {
  %zero = arith.constant 0 : i1
  %res = arith.cmpi ne, %arg0, %zero : i1
  return %res : i1
}

// CHECK-LABEL: @cmpiI1neVec
//  CHECK-SAME: (%[[ARG:.*]]: vector<4xi1>)
//       CHECK: return %[[ARG]]
func.func @cmpiI1neVec(%arg0: vector<4xi1>) -> vector<4xi1> {
  %zero = arith.constant dense<0> : vector<4xi1>
  %res = arith.cmpi ne, %arg0, %zero : vector<4xi1>
  return %res : vector<4xi1>
}

// CHECK-LABEL: @cmpiI1eqLhs
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK: return %[[ARG]]
func.func @cmpiI1eqLhs(%arg0: i1) -> i1 {
  %one = arith.constant 1 : i1
  %res = arith.cmpi eq, %one, %arg0  : i1
  return %res : i1
}

// CHECK-LABEL: @cmpiI1eqVecLhs
//  CHECK-SAME: (%[[ARG:.*]]: vector<4xi1>)
//       CHECK: return %[[ARG]]
func.func @cmpiI1eqVecLhs(%arg0: vector<4xi1>) -> vector<4xi1> {
  %one = arith.constant dense<1> : vector<4xi1>
  %res = arith.cmpi eq, %one, %arg0 : vector<4xi1>
  return %res : vector<4xi1>
}

// CHECK-LABEL: @cmpiI1neLhs
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK: return %[[ARG]]
func.func @cmpiI1neLhs(%arg0: i1) -> i1 {
  %zero = arith.constant 0 : i1
  %res = arith.cmpi ne, %zero, %arg0 : i1
  return %res : i1
}

// CHECK-LABEL: @cmpiI1neVecLhs
//  CHECK-SAME: (%[[ARG:.*]]: vector<4xi1>)
//       CHECK: return %[[ARG]]
func.func @cmpiI1neVecLhs(%arg0: vector<4xi1>) -> vector<4xi1> {
  %zero = arith.constant dense<0> : vector<4xi1>
  %res = arith.cmpi ne, %zero, %arg0 : vector<4xi1>
  return %res : vector<4xi1>
}

// Test case: Folding of comparisons with equal operands.
// CHECK-LABEL: @cmpi_equal_operands
//   CHECK-DAG:   %[[T:.*]] = arith.constant true
//   CHECK-DAG:   %[[F:.*]] = arith.constant false
//       CHECK:   return %[[T]], %[[T]], %[[T]], %[[T]], %[[T]],
//  CHECK-SAME:          %[[F]], %[[F]], %[[F]], %[[F]], %[[F]]
func.func @cmpi_equal_operands(%arg0: i64)
    -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  %0 = arith.cmpi eq, %arg0, %arg0 : i64
  %1 = arith.cmpi sle, %arg0, %arg0 : i64
  %2 = arith.cmpi sge, %arg0, %arg0 : i64
  %3 = arith.cmpi ule, %arg0, %arg0 : i64
  %4 = arith.cmpi uge, %arg0, %arg0 : i64
  %5 = arith.cmpi ne, %arg0, %arg0 : i64
  %6 = arith.cmpi slt, %arg0, %arg0 : i64
  %7 = arith.cmpi sgt, %arg0, %arg0 : i64
  %8 = arith.cmpi ult, %arg0, %arg0 : i64
  %9 = arith.cmpi ugt, %arg0, %arg0 : i64
  return %0, %1, %2, %3, %4, %5, %6, %7, %8, %9
      : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// Test case: Folding of comparisons with equal vector operands.
// CHECK-LABEL: @cmpi_equal_vector_operands
//   CHECK-DAG:   %[[T:.*]] = arith.constant dense<true>
//   CHECK-DAG:   %[[F:.*]] = arith.constant dense<false>
//       CHECK:   return %[[T]], %[[T]], %[[T]], %[[T]], %[[T]],
//  CHECK-SAME:          %[[F]], %[[F]], %[[F]], %[[F]], %[[F]]
func.func @cmpi_equal_vector_operands(%arg0: vector<1x8xi64>)
    -> (vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>,
        vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>,
	vector<1x8xi1>, vector<1x8xi1>) {
  %0 = arith.cmpi eq, %arg0, %arg0 : vector<1x8xi64>
  %1 = arith.cmpi sle, %arg0, %arg0 : vector<1x8xi64>
  %2 = arith.cmpi sge, %arg0, %arg0 : vector<1x8xi64>
  %3 = arith.cmpi ule, %arg0, %arg0 : vector<1x8xi64>
  %4 = arith.cmpi uge, %arg0, %arg0 : vector<1x8xi64>
  %5 = arith.cmpi ne, %arg0, %arg0 : vector<1x8xi64>
  %6 = arith.cmpi slt, %arg0, %arg0 : vector<1x8xi64>
  %7 = arith.cmpi sgt, %arg0, %arg0 : vector<1x8xi64>
  %8 = arith.cmpi ult, %arg0, %arg0 : vector<1x8xi64>
  %9 = arith.cmpi ugt, %arg0, %arg0 : vector<1x8xi64>
  return %0, %1, %2, %3, %4, %5, %6, %7, %8, %9
      : vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>,
        vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>, vector<1x8xi1>,
	vector<1x8xi1>, vector<1x8xi1>
}

// -----

// Test case: Move constant to the right side.
// CHECK-LABEL: @cmpi_const_right(
//  CHECK-SAME: %[[ARG:.*]]:
//       CHECK:   %[[C:.*]] = arith.constant 1 : i64
//       CHECK:   %[[R0:.*]] = arith.cmpi eq, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R1:.*]] = arith.cmpi sge, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R2:.*]] = arith.cmpi sle, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R3:.*]] = arith.cmpi uge, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R4:.*]] = arith.cmpi ule, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R5:.*]] = arith.cmpi ne, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R6:.*]] = arith.cmpi sgt, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R7:.*]] = arith.cmpi slt, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R8:.*]] = arith.cmpi ugt, %[[ARG]], %[[C]] : i64
//       CHECK:   %[[R9:.*]] = arith.cmpi ult, %[[ARG]], %[[C]] : i64
//       CHECK:   return %[[R0]], %[[R1]], %[[R2]], %[[R3]], %[[R4]],
//  CHECK-SAME:          %[[R5]], %[[R6]], %[[R7]], %[[R8]], %[[R9]]
func.func @cmpi_const_right(%arg0: i64)
    -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  %c1 = arith.constant 1 : i64
  %0 = arith.cmpi eq, %c1, %arg0 : i64
  %1 = arith.cmpi sle, %c1, %arg0 : i64
  %2 = arith.cmpi sge, %c1, %arg0 : i64
  %3 = arith.cmpi ule, %c1, %arg0 : i64
  %4 = arith.cmpi uge, %c1, %arg0 : i64
  %5 = arith.cmpi ne, %c1, %arg0 : i64
  %6 = arith.cmpi slt, %c1, %arg0 : i64
  %7 = arith.cmpi sgt, %c1, %arg0 : i64
  %8 = arith.cmpi ult, %c1, %arg0 : i64
  %9 = arith.cmpi ugt, %c1, %arg0 : i64
  return %0, %1, %2, %3, %4, %5, %6, %7, %8, %9
      : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// -----

// CHECK-LABEL: @cmpOfExtSI(
//  CHECK-NEXT:   return %arg0
func.func @cmpOfExtSI(%arg0: i1) -> i1 {
  %ext = arith.extsi %arg0 : i1 to i64
  %c0 = arith.constant 0 : i64
  %res = arith.cmpi ne, %ext, %c0 : i64
  return %res : i1
}

// CHECK-LABEL: @cmpOfExtUI(
//  CHECK-NEXT:   return %arg0
func.func @cmpOfExtUI(%arg0: i1) -> i1 {
  %ext = arith.extui %arg0 : i1 to i64
  %c0 = arith.constant 0 : i64
  %res = arith.cmpi ne, %ext, %c0 : i64
  return %res : i1
}

// -----

// CHECK-LABEL: @cmpOfExtSIVector(
//  CHECK-NEXT:   return %arg0
func.func @cmpOfExtSIVector(%arg0: vector<4xi1>) -> vector<4xi1> {
  %ext = arith.extsi %arg0 : vector<4xi1> to vector<4xi64>
  %c0 = arith.constant dense<0> : vector<4xi64>
  %res = arith.cmpi ne, %ext, %c0 : vector<4xi64>
  return %res : vector<4xi1>
}

// CHECK-LABEL: @cmpOfExtUIVector(
//  CHECK-NEXT:   return %arg0
func.func @cmpOfExtUIVector(%arg0: vector<4xi1>) -> vector<4xi1> {
  %ext = arith.extui %arg0 : vector<4xi1> to vector<4xi64>
  %c0 = arith.constant dense<0> : vector<4xi64>
  %res = arith.cmpi ne, %ext, %c0 : vector<4xi64>
  return %res : vector<4xi1>
}

// -----

// CHECK-LABEL: @extSIOfExtUI
//       CHECK:   %[[res:.+]] = arith.extui %arg0 : i1 to i64
//       CHECK:   return %[[res]]
func.func @extSIOfExtUI(%arg0: i1) -> i64 {
  %ext1 = arith.extui %arg0 : i1 to i8
  %ext2 = arith.extsi %ext1 : i8 to i64
  return %ext2 : i64
}

// CHECK-LABEL: @extSIOfExtUI_nneg
//       CHECK:   %[[res:.+]] = arith.extui %arg0 nneg : i1 to i64
//       CHECK:   return %[[res]]
func.func @extSIOfExtUI_nneg(%arg0: i1) -> i64 {
  %ext1 = arith.extui %arg0 nneg : i1 to i8
  %ext2 = arith.extsi %ext1 : i8 to i64
  return %ext2 : i64
}

// CHECK-LABEL: @extUIOfExtUI
//       CHECK:   %[[res:.+]] = arith.extui %arg0 : i1 to i64
//       CHECK:   return %[[res]]
func.func @extUIOfExtUI(%arg0: i1) -> i64 {
  %ext1 = arith.extui %arg0 : i1 to i8
  %ext2 = arith.extui %ext1 : i8 to i64
  return %ext2 : i64
}

// CHECK-LABEL: @extUIOfExtUI_outer_nneg
//       CHECK:   %[[res:.+]] = arith.extui %arg0 : i1 to i64
//       CHECK:   return %[[res]]
func.func @extUIOfExtUI_outer_nneg(%arg0: i1) -> i64 {
  %ext1 = arith.extui %arg0 : i1 to i8
  %ext2 = arith.extui %ext1 nneg : i8 to i64
  return %ext2 : i64
}

// CHECK-LABEL: @extUIOfExtUI_inner_nneg
//       CHECK:   %[[res:.+]] = arith.extui %arg0 nneg : i8 to i64
//       CHECK:   return %[[res]]
func.func @extUIOfExtUI_inner_nneg(%arg0: i8) -> i64 {
  %ext1 = arith.extui %arg0 nneg : i8 to i32
  %ext2 = arith.extui %ext1 : i32 to i64
  return %ext2 : i64
}

// CHECK-LABEL: @extUIOfExtUI_both_nneg
//       CHECK:   %[[res:.+]] = arith.extui %arg0 nneg : i8 to i64
//       CHECK:   return %[[res]]
func.func @extUIOfExtUI_both_nneg(%arg0: i8) -> i64 {
  %ext1 = arith.extui %arg0 nneg : i8 to i32
  %ext2 = arith.extui %ext1 nneg : i32 to i64
  return %ext2 : i64
}

// CHECK-LABEL: @extSIOfExtSI
//       CHECK:   %[[res:.+]] = arith.extsi %arg0 : i1 to i64
//       CHECK:   return %[[res]]
func.func @extSIOfExtSI(%arg0: i1) -> i64 {
  %ext1 = arith.extsi %arg0 : i1 to i8
  %ext2 = arith.extsi %ext1 : i8 to i64
  return %ext2 : i64
}

// -----

// CHECK-LABEL: @cmpIExtSINE
//       CHECK:  %[[comb:.+]] = arith.cmpi ne, %arg0, %arg1 : i8
//       CHECK:   return %[[comb]]
func.func @cmpIExtSINE(%arg0: i8, %arg1: i8) -> i1 {
  %ext0 = arith.extsi %arg0 : i8 to i64
  %ext1 = arith.extsi %arg1 : i8 to i64
  %res = arith.cmpi ne, %ext0, %ext1 : i64
  return %res : i1
}

// CHECK-LABEL: @cmpIExtSIEQ
//       CHECK:  %[[comb:.+]] = arith.cmpi eq, %arg0, %arg1 : i8
//       CHECK:   return %[[comb]]
func.func @cmpIExtSIEQ(%arg0: i8, %arg1: i8) -> i1 {
  %ext0 = arith.extsi %arg0 : i8 to i64
  %ext1 = arith.extsi %arg1 : i8 to i64
  %res = arith.cmpi eq, %ext0, %ext1 : i64
  return %res : i1
}

// CHECK-LABEL: @cmpIExtUINE
//       CHECK:  %[[comb:.+]] = arith.cmpi ne, %arg0, %arg1 : i8
//       CHECK:   return %[[comb]]
func.func @cmpIExtUINE(%arg0: i8, %arg1: i8) -> i1 {
  %ext0 = arith.extui %arg0 : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.cmpi ne, %ext0, %ext1 : i64
  return %res : i1
}

// CHECK-LABEL: @cmpIExtUIEQ
//       CHECK:  %[[comb:.+]] = arith.cmpi eq, %arg0, %arg1 : i8
//       CHECK:   return %[[comb]]
func.func @cmpIExtUIEQ(%arg0: i8, %arg1: i8) -> i1 {
  %ext0 = arith.extui %arg0 : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.cmpi eq, %ext0, %ext1 : i64
  return %res : i1
}

// CHECK-LABEL: @cmpIFoldEQ
//       CHECK:  %[[res:.+]] = arith.constant dense<[true, true, false]> : vector<3xi1>
//       CHECK:   return %[[res]]
func.func @cmpIFoldEQ() -> vector<3xi1> {
  %lhs = arith.constant dense<[1, 2, 3]> : vector<3xi32>
  %rhs = arith.constant dense<[1, 2, 4]> : vector<3xi32>
  %res = arith.cmpi eq, %lhs, %rhs : vector<3xi32>
  return %res : vector<3xi1>
}

// CHECK-LABEL: @cmpIFoldNE
//       CHECK:  %[[res:.+]] = arith.constant dense<[false, false, true]> : vector<3xi1>
//       CHECK:   return %[[res]]
func.func @cmpIFoldNE() -> vector<3xi1> {
  %lhs = arith.constant dense<[1, 2, 3]> : vector<3xi32>
  %rhs = arith.constant dense<[1, 2, 4]> : vector<3xi32>
  %res = arith.cmpi ne, %lhs, %rhs : vector<3xi32>
  return %res : vector<3xi1>
}

// CHECK-LABEL: @cmpIFoldSGE
//       CHECK:  %[[res:.+]] = arith.constant dense<[true, true, false]> : vector<3xi1>
//       CHECK:   return %[[res]]
func.func @cmpIFoldSGE() -> vector<3xi1> {
  %lhs = arith.constant dense<2> : vector<3xi32>
  %rhs = arith.constant dense<[1, 2, 4]> : vector<3xi32>
  %res = arith.cmpi sge, %lhs, %rhs : vector<3xi32>
  return %res : vector<3xi1>
}

// CHECK-LABEL: @cmpIFoldULT
//       CHECK:  %[[res:.+]] = arith.constant dense<false> : vector<3xi1>
//       CHECK:   return %[[res]]
func.func @cmpIFoldULT() -> vector<3xi1> {
  %lhs = arith.constant dense<2> : vector<3xi32>
  %rhs = arith.constant dense<1> : vector<3xi32>
  %res = arith.cmpi ult, %lhs, %rhs : vector<3xi32>
  return %res : vector<3xi1>
}

// -----

// CHECK-LABEL: @andOfExtSI
//       CHECK:  %[[comb:.+]] = arith.andi %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extsi %[[comb]] : i8 to i64
//       CHECK:   return %[[ext]]
func.func @andOfExtSI(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extsi %arg0 : i8 to i64
  %ext1 = arith.extsi %arg1 : i8 to i64
  %res = arith.andi %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @andOfExtUI
//       CHECK:  %[[comb:.+]] = arith.andi %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] : i8 to i64
//       CHECK:   return %[[ext]]
func.func @andOfExtUI(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.andi %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @andOfExtUI_nneg_lhs
//       CHECK:  %[[comb:.+]] = arith.andi %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] nneg : i8 to i64
//       CHECK:   return %[[ext]]
func.func @andOfExtUI_nneg_lhs(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 nneg : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.andi %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @andOfExtUI_nneg_rhs
//       CHECK:  %[[comb:.+]] = arith.andi %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] nneg : i8 to i64
//       CHECK:   return %[[ext]]
func.func @andOfExtUI_nneg_rhs(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 : i8 to i64
  %ext1 = arith.extui %arg1 nneg : i8 to i64
  %res = arith.andi %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @andOfExtUI_nneg_both
//       CHECK:  %[[comb:.+]] = arith.andi %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] nneg : i8 to i64
//       CHECK:   return %[[ext]]
func.func @andOfExtUI_nneg_both(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 nneg : i8 to i64
  %ext1 = arith.extui %arg1 nneg : i8 to i64
  %res = arith.andi %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @orOfExtSI
//       CHECK:  %[[comb:.+]] = arith.ori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extsi %[[comb]] : i8 to i64
//       CHECK:   return %[[ext]]
func.func @orOfExtSI(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extsi %arg0 : i8 to i64
  %ext1 = arith.extsi %arg1 : i8 to i64
  %res = arith.ori %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @orOfExtUI
//       CHECK:  %[[comb:.+]] = arith.ori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] : i8 to i64
//       CHECK:   return %[[ext]]
func.func @orOfExtUI(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.ori %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @orOfExtUI_nneg_both
//       CHECK:  %[[comb:.+]] = arith.ori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] nneg : i8 to i64
//       CHECK:   return %[[ext]]
func.func @orOfExtUI_nneg_both(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 nneg : i8 to i64
  %ext1 = arith.extui %arg1 nneg : i8 to i64
  %res = arith.ori %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @orOfExtUI_nneg_mixed
//       CHECK:  %[[comb:.+]] = arith.ori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] : i8 to i64
//   CHECK-NOT:  nneg
//       CHECK:   return %[[ext]]
func.func @orOfExtUI_nneg_mixed(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 nneg : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.ori %ext0, %ext1 : i64
  return %res : i64
}

// -----

// CHECK-LABEL: @andOfAndConstant
//       CHECK:   %[[cres:.+]] = arith.constant 8 : i32
//       CHECK:   %[[and:.+]] = arith.andi %arg0, %[[cres]] : i32
//       CHECK:   return %[[and]]
func.func @andOfAndConstant(%arg0: i32) -> i32 {
  %c12 = arith.constant 12 : i32
  %c10 = arith.constant 10 : i32
  %a1 = arith.andi %arg0, %c12 : i32
  %a2 = arith.andi %a1, %c10 : i32
  return %a2 : i32
}

// -----

// CHECK-LABEL: @andOfAndConstantIndex
//       CHECK:   %[[cres:.+]] = arith.constant 8 : index
//       CHECK:   %[[and:.+]] = arith.andi %arg0, %[[cres]] : index
//       CHECK:   return %[[and]]
func.func @andOfAndConstantIndex(%arg0: index) -> index {
  %c12 = arith.constant 12 : index
  %c10 = arith.constant 10 : index
  %a1 = arith.andi %arg0, %c12 : index
  %a2 = arith.andi %a1, %c10 : index
  return %a2 : index
}

// -----

// CHECK-LABEL: @andOfAndConstantMultiUse
//       CHECK:   %[[C8:.+]] = arith.constant 8 : i32
//       CHECK:   %[[C12:.+]] = arith.constant 12 : i32
//       CHECK:   %[[A1:.+]] = arith.andi %arg0, %[[C12]] : i32
//       CHECK:   %[[A2:.+]] = arith.andi %arg0, %[[C8]] : i32
//       CHECK:   return %[[A1]], %[[A2]]
func.func @andOfAndConstantMultiUse(%arg0: i32) -> (i32, i32) {
  %c12 = arith.constant 12 : i32
  %c10 = arith.constant 10 : i32
  %a1 = arith.andi %arg0, %c12 : i32
  %a2 = arith.andi %a1, %c10 : i32
  return %a1, %a2 : i32, i32
}

// -----

// CHECK-LABEL: @andOfAndConstantChain
//       CHECK:   %[[C8:.+]] = arith.constant 8 : i32
//       CHECK:   %[[C12:.+]] = arith.constant 12 : i32
//       CHECK:   %[[C14:.+]] = arith.constant 14 : i32
//       CHECK:   %[[A1:.+]] = arith.andi %arg0, %[[C14]] : i32
//       CHECK:   %[[A2:.+]] = arith.andi %arg0, %[[C12]] : i32
//       CHECK:   %[[A3:.+]] = arith.andi %arg0, %[[C8]] : i32
//       CHECK:   return %[[A1]], %[[A2]], %[[A3]]
func.func @andOfAndConstantChain(%arg0: i32) -> (i32, i32, i32) {
  %c14 = arith.constant 14 : i32
  %c13 = arith.constant 13 : i32
  %c11 = arith.constant 11 : i32
  %a1 = arith.andi %arg0, %c14 : i32
  %a2 = arith.andi %a1, %c13 : i32
  %a3 = arith.andi %a2, %c11 : i32
  return %a1, %a2, %a3 : i32, i32, i32
}

// -----

// CHECK-LABEL: @orOfOrConstant
//       CHECK:   %[[cres:.+]] = arith.constant 14 : i32
//       CHECK:   %[[or:.+]] = arith.ori %arg0, %[[cres]] : i32
//       CHECK:   return %[[or]]
func.func @orOfOrConstant(%arg0: i32) -> i32 {
  %c12 = arith.constant 12 : i32
  %c10 = arith.constant 10 : i32
  %o1 = arith.ori %arg0, %c12 : i32
  %o2 = arith.ori %o1, %c10 : i32
  return %o2 : i32
}

// -----

// CHECK-LABEL: @orOfOrConstantIndex
//       CHECK:   %[[cres:.+]] = arith.constant 14 : index
//       CHECK:   %[[or:.+]] = arith.ori %arg0, %[[cres]] : index
//       CHECK:   return %[[or]]
func.func @orOfOrConstantIndex(%arg0: index) -> index {
  %c12 = arith.constant 12 : index
  %c10 = arith.constant 10 : index
  %o1 = arith.ori %arg0, %c12 : index
  %o2 = arith.ori %o1, %c10 : index
  return %o2 : index
}

// -----

// CHECK-LABEL: @orOfOrConstantMultiUse
//       CHECK:   %[[C14:.+]] = arith.constant 14 : i32
//       CHECK:   %[[C12:.+]] = arith.constant 12 : i32
//       CHECK:   %[[O1:.+]] = arith.ori %arg0, %[[C12]] : i32
//       CHECK:   %[[O2:.+]] = arith.ori %arg0, %[[C14]] : i32
//       CHECK:   return %[[O1]], %[[O2]]
func.func @orOfOrConstantMultiUse(%arg0: i32) -> (i32, i32) {
  %c12 = arith.constant 12 : i32
  %c10 = arith.constant 10 : i32
  %o1 = arith.ori %arg0, %c12 : i32
  %o2 = arith.ori %o1, %c10 : i32
  return %o1, %o2 : i32, i32
}

// -----

// Negative test case to ensure no further folding is performed when there's a type mismatch between the values and the result.
// CHECK-LABEL:   func.func @nested_andi() -> i32 {
// CHECK:           %[[VAL_0:.*]] = "test.constant"() <{value = 2147483647 : i64}> : () -> i32
// CHECK:           %[[VAL_1:.*]] = "test.constant"() <{value = -2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_2:.*]] = "test.constant"() <{value = 2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_3:.*]] = arith.andi %[[VAL_0]], %[[VAL_1]] : i32
// CHECK:           %[[VAL_4:.*]] = arith.andi %[[VAL_3]], %[[VAL_2]] : i32
// CHECK:           return %[[VAL_4]] : i32
// CHECK:         }
func.func @nested_andi() -> (i32) {
  %0 = "test.constant"() {value = 0x7fffffff} : () -> i32
  %1 = "test.constant"() {value = -2147483648} : () -> i32
  %2 = "test.constant"() {value = 0x80000000} : () -> i32
  %4 = arith.andi %0, %1 : i32
  %5 = arith.andi %4, %2 : i32
  return %5 : i32
}

// -----

// Negative test case to ensure no further folding is performed when there's a type mismatch between the values and the result.
// CHECK-LABEL:   func.func @nested_ori() -> i32 {
// CHECK:           %[[VAL_0:.*]] = "test.constant"() <{value = 2147483647 : i64}> : () -> i32
// CHECK:           %[[VAL_1:.*]] = "test.constant"() <{value = -2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_2:.*]] = "test.constant"() <{value = 2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_3:.*]] = arith.ori %[[VAL_0]], %[[VAL_1]] : i32
// CHECK:           %[[VAL_4:.*]] = arith.ori %[[VAL_3]], %[[VAL_2]] : i32
// CHECK:           return %[[VAL_4]] : i32
// CHECK:         }
func.func @nested_ori() -> (i32) {
  %0 = "test.constant"() {value = 0x7fffffff} : () -> i32
  %1 = "test.constant"() {value = -2147483648} : () -> i32
  %2 = "test.constant"() {value = 0x80000000} : () -> i32
  %4 = arith.ori %0, %1 : i32
  %5 = arith.ori %4, %2 : i32
  return %5 : i32
}

// -----

// CHECK-LABEL: @indexCastOfSignExtend
//       CHECK:   %[[res:.+]] = arith.index_cast %arg0 : i8 to index
//       CHECK:   return %[[res]]
func.func @indexCastOfSignExtend(%arg0: i8) -> index {
  %ext = arith.extsi %arg0 : i8 to i16
  %idx = arith.index_cast %ext : i16 to index
  return %idx : index
}

// CHECK-LABEL: @indexCastUIOfUnsignedExtend
//       CHECK:   %[[res:.+]] = arith.index_castui %arg0 : i8 to index
//       CHECK:   return %[[res]]
func.func @indexCastUIOfUnsignedExtend(%arg0: i8) -> index {
  %ext = arith.extui %arg0 : i8 to i16
  %idx = arith.index_castui %ext : i16 to index
  return %idx : index
}

// CHECK-LABEL: @indexCastUIOfUnsignedExtend_nneg_on_extui
//       CHECK:   %[[res:.+]] = arith.index_castui %arg0 nneg : i8 to index
//       CHECK:   return %[[res]]
func.func @indexCastUIOfUnsignedExtend_nneg_on_extui(%arg0: i8) -> index {
  %ext = arith.extui %arg0 nneg : i8 to i16
  %idx = arith.index_castui %ext : i16 to index
  return %idx : index
}

// CHECK-LABEL: @indexCastUIOfUnsignedExtend_nneg_on_castui
//       CHECK:   %[[res:.+]] = arith.index_castui %arg0 : i8 to index
//   CHECK-NOT:   nneg
//       CHECK:   return %[[res]]
func.func @indexCastUIOfUnsignedExtend_nneg_on_castui(%arg0: i8) -> index {
  %ext = arith.extui %arg0 : i8 to i16
  %idx = arith.index_castui %ext nneg : i16 to index
  return %idx : index
}

// CHECK-LABEL: @indexCastFold
//       CHECK:   %[[res:.*]] = arith.constant -2 : index
//       CHECK:   return %[[res]]
func.func @indexCastFold() -> index {
  %c-2 = arith.constant -2 : i8
  %idx = arith.index_cast %c-2 : i8 to index
  return %idx : index
}

// CHECK-LABEL: @indexCastFoldIndexToInt
//       CHECK:   %[[res:.*]] = arith.constant 1 : i32
//       CHECK:   return %[[res]]
func.func @indexCastFoldIndexToInt() -> i32 {
  %c1 = arith.constant 1 : index
  %int = arith.index_cast %c1 : index to i32
  return %int : i32
}

// CHECK-LABEL: @indexCastFoldSplatVector
//       CHECK:   %[[res:.*]] = arith.constant dense<42> : vector<3xindex>
//       CHECK:   return %[[res]] : vector<3xindex>
func.func @indexCastFoldSplatVector() -> vector<3xindex> {
  %cst = arith.constant dense<42> : vector<3xi32>
  %int = arith.index_cast %cst : vector<3xi32> to vector<3xindex>
  return %int : vector<3xindex>
}

// CHECK-LABEL: @indexCastFoldVector
//       CHECK:   %[[res:.*]] = arith.constant dense<[1, 2, 3]> : vector<3xindex>
//       CHECK:   return %[[res]] : vector<3xindex>
func.func @indexCastFoldVector() -> vector<3xindex> {
  %cst = arith.constant dense<[1, 2, 3]> : vector<3xi32>
  %int = arith.index_cast %cst : vector<3xi32> to vector<3xindex>
  return %int : vector<3xindex>
}

// CHECK-LABEL: @indexCastFoldSplatVectorIndexToInt
//       CHECK:   %[[res:.*]] = arith.constant dense<42> : vector<3xi32>
//       CHECK:   return %[[res]] : vector<3xi32>
func.func @indexCastFoldSplatVectorIndexToInt() -> vector<3xi32> {
  %cst = arith.constant dense<42> : vector<3xindex>
  %int = arith.index_cast %cst : vector<3xindex> to vector<3xi32>
  return %int : vector<3xi32>
}

// CHECK-LABEL: @indexCastFoldVectorIndexToInt
//       CHECK:   %[[res:.*]] = arith.constant dense<[1, 2, 3]> : vector<3xi32>
//       CHECK:   return %[[res]] : vector<3xi32>
func.func @indexCastFoldVectorIndexToInt() -> vector<3xi32> {
  %cst = arith.constant dense<[1, 2, 3]> : vector<3xindex>
  %int = arith.index_cast %cst : vector<3xindex> to vector<3xi32>
  return %int : vector<3xi32>
}

// CHECK-LABEL: @indexCastUIFold
//       CHECK:   %[[res:.*]] = arith.constant 254 : index
//       CHECK:   return %[[res]]
func.func @indexCastUIFold() -> index {
  %c-2 = arith.constant -2 : i8
  %idx = arith.index_castui %c-2 : i8 to index
  return %idx : index
}

// CHECK-LABEL: @indexCastUIFoldSplatVector
//       CHECK:   %[[res:.*]] = arith.constant dense<42> : vector<3xindex>
//       CHECK:   return %[[res]] : vector<3xindex>
func.func @indexCastUIFoldSplatVector() -> vector<3xindex> {
  %cst = arith.constant dense<42> : vector<3xi32>
  %int = arith.index_castui %cst : vector<3xi32> to vector<3xindex>
  return %int : vector<3xindex>
}

// CHECK-LABEL: @indexCastUIFoldVector
//       CHECK:   %[[res:.*]] = arith.constant dense<[1, 2, 3]> : vector<3xindex>
//       CHECK:   return %[[res]] : vector<3xindex>
func.func @indexCastUIFoldVector() -> vector<3xindex> {
  %cst = arith.constant dense<[1, 2, 3]> : vector<3xi32>
  %int = arith.index_castui %cst : vector<3xi32> to vector<3xindex>
  return %int : vector<3xindex>
}

// CHECK-LABEL: @indexCastUIFoldIndexToInt
//       CHECK:   %[[res:.*]] = arith.constant 1 : i32
//       CHECK:   return %[[res]]
func.func @indexCastUIFoldIndexToInt() -> i32 {
  %c1 = arith.constant 1 : index
  %int = arith.index_castui %c1 : index to i32
  return %int : i32
}

// CHECK-LABEL: @indexCastUIFoldSplatVectorIndexToInt
//       CHECK:   %[[res:.*]] = arith.constant dense<42> : vector<3xi32>
//       CHECK:   return %[[res]] : vector<3xi32>
func.func @indexCastUIFoldSplatVectorIndexToInt() -> vector<3xi32> {
  %cst = arith.constant dense<42> : vector<3xindex>
  %int = arith.index_castui %cst : vector<3xindex> to vector<3xi32>
  return %int : vector<3xi32>
}

// CHECK-LABEL: @indexCastUIFoldVectorIndexToInt
//       CHECK:   %[[res:.*]] = arith.constant dense<[1, 2, 3]> : vector<3xi32>
//       CHECK:   return %[[res]] : vector<3xi32>
func.func @indexCastUIFoldVectorIndexToInt() -> vector<3xi32> {
  %cst = arith.constant dense<[1, 2, 3]> : vector<3xindex>
  %int = arith.index_castui %cst : vector<3xindex> to vector<3xi32>
  return %int : vector<3xi32>
}

// CHECK-LABEL: @indexCastOfIndexCast_lossless
// The intermediate index type (64 bits) is at least as wide as i64 (64 bits),
// so the round-trip is lossless and the chain folds away.
//       CHECK:   return %arg0
func.func @indexCastOfIndexCast_lossless(%arg0: i64) -> i64 {
  %0 = arith.index_cast %arg0 : i64 to index
  %1 = arith.index_cast %0 : index to i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @indexCastOfIndexCast_lossy
// The intermediate i8 type (8 bits) is narrower than index (64 bits), so
// folding would drop the truncation — must be preserved.
//       CHECK:   %[[a:.+]] = arith.index_cast %arg0 : index to i8
//       CHECK:   %[[b:.+]] = arith.index_cast %[[a]] : i8 to index
//       CHECK:   return %[[b]]
func.func @indexCastOfIndexCast_lossy(%arg0: index) -> index {
  %0 = arith.index_cast %arg0 : index to i8
  %1 = arith.index_cast %0 : i8 to index
  return %1 : index
}

// -----

// CHECK-LABEL: @indexCastUIOfIndexCastUI_lossless
// The intermediate index type is at least as wide as i64, so the chain folds.
//       CHECK:   return %arg0
func.func @indexCastUIOfIndexCastUI_lossless(%arg0: i64) -> i64 {
  %0 = arith.index_castui %arg0 : i64 to index
  %1 = arith.index_castui %0 : index to i64
  return %1 : i64
}

// -----

// CHECK-LABEL: @indexCastUIOfIndexCastUI_lossy
// The intermediate i8 is narrower than index, so the truncation must be kept.
//       CHECK:   %[[a:.+]] = arith.index_castui %arg0 : index to i8
//       CHECK:   %[[b:.+]] = arith.index_castui %[[a]] : i8 to index
//       CHECK:   return %[[b]]
func.func @indexCastUIOfIndexCastUI_lossy(%arg0: index) -> index {
  %0 = arith.index_castui %arg0 : index to i8
  %1 = arith.index_castui %0 : i8 to index
  return %1 : index
}

// -----

// CHECK-LABEL: @indexCastUIOfIndexCastUI_3way_lossy
// Regression test for the original bug: a 3-element chain where the outermost
// cast pair would be incorrectly folded away, dropping the i8 truncation.
//       CHECK:   %[[a:.*]] = arith.index_castui %arg0 : i64 to index
//       CHECK:   %[[b:.*]] = arith.index_castui %[[a]] : index to i8
//       CHECK:   %[[c:.*]] = arith.index_castui %[[b]] : i8 to index
//       CHECK:   return %[[c]]
func.func @indexCastUIOfIndexCastUI_3way_lossy(%arg0: i64) -> index {
  %0 = arith.index_castui %arg0 : i64 to index
  %1 = arith.index_castui %0 : index to i8
  %2 = arith.index_castui %1 : i8 to index
  return %2 : index
}

// -----

// CHECK-LABEL: @indexCastOfIndexCast_3way_lossy
// Signed 3-way chain where the outermost pair folds (i64->index is lossless
// since 64 >= 64) but the inner i8 truncation is preserved.  The net result
// is that %2 becomes %0 directly, collapsing the last two casts.
//       CHECK:   %[[a:.*]] = arith.index_cast %arg0 : i8 to index
//       CHECK:   return %[[a]]
func.func @indexCastOfIndexCast_3way_lossy(%arg0: i8) -> index {
  %0 = arith.index_cast %arg0 : i8 to index
  %1 = arith.index_cast %0 : index to i64
  %2 = arith.index_cast %1 : i64 to index
  return %2 : index
}

// -----

// CHECK-LABEL: @indexCastOfIndexCast_i8_roundtrip
// i8 -> index -> i8: the intermediate index is at least as wide as i8 (64 >= 8),
// so the round-trip is lossless and the chain folds away.
//       CHECK:   return %arg0
func.func @indexCastOfIndexCast_i8_roundtrip(%arg0: i8) -> i8 {
  %0 = arith.index_cast %arg0 : i8 to index
  %1 = arith.index_cast %0 : index to i8
  return %1 : i8
}

// -----

// CHECK-LABEL: @indexCastOfIndexCast_vector_lossy
// vector<3xi128> -> vector<3xindex> -> vector<3xi128>: i128 (128 bits) is wider
// than the 64-bit index, so the cast is lossy and must NOT fold.
//       CHECK:   %[[a:.+]] = arith.index_cast %arg0 : vector<3xi128> to vector<3xindex>
//       CHECK:   %[[b:.+]] = arith.index_cast %[[a]] : vector<3xindex> to vector<3xi128>
//       CHECK:   return %[[b]]
func.func @indexCastOfIndexCast_vector_lossy(%arg0: vector<3xi128>) -> vector<3xi128> {
  %0 = arith.index_cast %arg0 : vector<3xi128> to vector<3xindex>
  %1 = arith.index_cast %0 : vector<3xindex> to vector<3xi128>
  return %1 : vector<3xi128>
}

// -----

// CHECK-LABEL: @signExtendConstant
//       CHECK:   %[[cres:.+]] = arith.constant -2 : i16
//       CHECK:   return %[[cres]]
func.func @signExtendConstant() -> i16 {
  %c-2 = arith.constant -2 : i8
  %ext = arith.extsi %c-2 : i8 to i16
  return %ext : i16
}

// CHECK-LABEL: @signExtendConstantSplat
//       CHECK:   %[[cres:.+]] = arith.constant dense<-2> : vector<4xi16>
//       CHECK:   return %[[cres]]
func.func @signExtendConstantSplat() -> vector<4xi16> {
  %c-2 = arith.constant -2 : i8
  %splat = vector.broadcast %c-2 : i8 to vector<4xi8>
  %ext = arith.extsi %splat : vector<4xi8> to vector<4xi16>
  return %ext : vector<4xi16>
}

// CHECK-LABEL: @signExtendConstantVector
//       CHECK:   %[[cres:.+]] = arith.constant dense<[1, 3, 5, 7]> : vector<4xi16>
//       CHECK:   return %[[cres]]
func.func @signExtendConstantVector() -> vector<4xi16> {
  %vector = arith.constant dense<[1, 3, 5, 7]> : vector<4xi8>
  %ext = arith.extsi %vector : vector<4xi8> to vector<4xi16>
  return %ext : vector<4xi16>
}

// CHECK-LABEL: @unsignedExtendConstant
//       CHECK:   %[[cres:.+]] = arith.constant 2 : i16
//       CHECK:   return %[[cres]]
func.func @unsignedExtendConstant() -> i16 {
  %c2 = arith.constant 2 : i8
  %ext = arith.extui %c2 : i8 to i16
  return %ext : i16
}

// CHECK-LABEL: @unsignedExtendConstantSplat
//       CHECK:   %[[cres:.+]] = arith.constant dense<2> : vector<4xi16>
//       CHECK:   return %[[cres]]
func.func @unsignedExtendConstantSplat() -> vector<4xi16> {
  %c2 = arith.constant 2 : i8
  %splat = vector.broadcast %c2 : i8 to vector<4xi8>
  %ext = arith.extui %splat : vector<4xi8> to vector<4xi16>
  return %ext : vector<4xi16>
}

// CHECK-LABEL: @unsignedExtendConstantVector
//       CHECK:   %[[cres:.+]] = arith.constant dense<[1, 3, 5, 7]> : vector<4xi16>
//       CHECK:   return %[[cres]]
func.func @unsignedExtendConstantVector() -> vector<4xi16> {
  %vector = arith.constant dense<[1, 3, 5, 7]> : vector<4xi8>
  %ext = arith.extui %vector : vector<4xi8> to vector<4xi16>
  return %ext : vector<4xi16>
}

// CHECK-LABEL: @extFPConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : f64
//       CHECK:   return %[[cres]]
func.func @extFPConstant() -> f64 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.extf %cst : f32 to f64
  return %0 : f64
}

// CHECK-LABEL: @extFPVectorConstant
//       CHECK:   %[[cres:.+]] = arith.constant dense<[0.000000e+00, 1.000000e+00]> : vector<2xf128>
//       CHECK:   return %[[cres]]
func.func @extFPVectorConstant() -> vector<2xf128> {
  %cst = arith.constant dense<[0.000000e+00, 1.000000e+00]> : vector<2xf80>
  %0 = arith.extf %cst : vector<2xf80> to vector<2xf128>
  return %0 : vector<2xf128>
}

// A f8E8M0FNU NaN has no payload bits; folding must not turn it into an Inf.
// CHECK-LABEL: @extFPConstantE8M0NaN
//       CHECK:   %[[cres:.+]] = arith.constant 0x7FC00000 : f32
//       CHECK:   return %[[cres]]
func.func @extFPConstantE8M0NaN() -> f32 {
  %cst = arith.constant 0xFF : f8E8M0FNU
  %0 = arith.extf %cst : f8E8M0FNU to f32
  return %0 : f32
}

// CHECK-LABEL: @extFPVectorConstantE8M0NaN
//       CHECK:   %[[cres:.+]] = arith.constant dense<[1.000000e+00, 0x7FC00000]> : vector<2xf32>
//       CHECK:   return %[[cres]]
func.func @extFPVectorConstantE8M0NaN() -> vector<2xf32> {
  %cst = arith.constant dense<[1.000000e+00, 0xFF]> : vector<2xf8E8M0FNU>
  %0 = arith.extf %cst : vector<2xf8E8M0FNU> to vector<2xf32>
  return %0 : vector<2xf32>
}

// A f8E8M0FNU scale stands for 2^scale, so this is 1.5 * 2^2.
// CHECK-LABEL: @scalingExtFConstant
//       CHECK:   %[[cres:.+]] = arith.constant 6.000000e+00 : f32
//       CHECK:   return %[[cres]]
func.func @scalingExtFConstant() -> f32 {
  %in = arith.constant 1.500000e+00 : f4E2M1FN
  %scale = arith.constant 4.000000e+00 : f8E8M0FNU
  %0 = arith.scaling_extf %in, %scale : f4E2M1FN, f8E8M0FNU to f32
  return %0 : f32
}

// CHECK-LABEL: @scalingExtFVectorConstant
//       CHECK:   %[[cres:.+]] = arith.constant dense<[2.000000e+00, 8.000000e+00]> : vector<2xf32>
//       CHECK:   return %[[cres]]
func.func @scalingExtFVectorConstant() -> vector<2xf32> {
  %in = arith.constant dense<[1.000000e+00, 2.000000e+00]> : vector<2xf4E2M1FN>
  %scale = arith.constant dense<[2.000000e+00, 4.000000e+00]> : vector<2xf8E8M0FNU>
  %0 = arith.scaling_extf %in, %scale : vector<2xf4E2M1FN>, vector<2xf8E8M0FNU> to vector<2xf32>
  return %0 : vector<2xf32>
}

// CHECK-LABEL: @scalingExtFSplatConstant
//       CHECK:   %[[cres:.+]] = arith.constant dense<3.000000e+00> : vector<4xf32>
//       CHECK:   return %[[cres]]
func.func @scalingExtFSplatConstant() -> vector<4xf32> {
  %in = arith.constant dense<1.500000e+00> : vector<4xf4E2M1FN>
  %scale = arith.constant dense<2.000000e+00> : vector<4xf8E8M0FNU>
  %0 = arith.scaling_extf %in, %scale : vector<4xf4E2M1FN>, vector<4xf8E8M0FNU> to vector<4xf32>
  return %0 : vector<4xf32>
}

// The op propagates NaN from either operand. 0xFF is the only f8E8M0FNU NaN.
// CHECK-LABEL: @scalingExtFNaNScaleConstant
//       CHECK:   %[[cres:.+]] = arith.constant 0x7FC00000 : f32
//       CHECK:   return %[[cres]]
func.func @scalingExtFNaNScaleConstant() -> f32 {
  %in = arith.constant 1.500000e+00 : f4E2M1FN
  %scale = arith.constant 0xFF : f8E8M0FNU
  %0 = arith.scaling_extf %in, %scale : f4E2M1FN, f8E8M0FNU to f32
  return %0 : f32
}

// Test that scales which are not already f8E8M0FNU are NOT folded: what such a
// scale means is unsettled (https://github.com/llvm/llvm-project/issues/215295).
// CHECK-LABEL: @scalingExtFNonE8M0ScaleConstant
//       CHECK:   arith.scaling_extf
func.func @scalingExtFNonE8M0ScaleConstant() -> f32 {
  %in = arith.constant 1.500000e+00 : f4E2M1FN
  %scale = arith.constant 1.000000e+00 : f16
  %0 = arith.scaling_extf %in, %scale : f4E2M1FN, f16 to f32
  return %0 : f32
}

// Test that cases where widening the scale is lossy are NOT folded: 0xFE is
// 2^127, which overflows f16.
// CHECK-LABEL: @scalingExtFOverflowingScaleConstant
//       CHECK:   arith.scaling_extf
func.func @scalingExtFOverflowingScaleConstant() -> f16 {
  %in = arith.constant 1.500000e+00 : f4E2M1FN
  %scale = arith.constant 0xFE : f8E8M0FNU
  %0 = arith.scaling_extf %in, %scale : f4E2M1FN, f8E8M0FNU to f16
  return %0 : f16
}

// CHECK-LABEL: @scalingExtFPoisonScale
//       CHECK:   %[[cres:.+]] = ub.poison : f32
//       CHECK:   return %[[cres]]
func.func @scalingExtFPoisonScale(%in: f4E2M1FN) -> f32 {
  %scale = ub.poison : f8E8M0FNU
  %0 = arith.scaling_extf %in, %scale : f4E2M1FN, f8E8M0FNU to f32
  return %0 : f32
}

// CHECK-LABEL: @truncExtf
//       CHECK:  %[[EXT:.*]] = arith.extf %arg0 : f32 to f64
//       CHECK:  %[[TRUNC:.*]] = arith.truncf %[[EXT]] : f64 to f32
//       CHECK:  return %[[TRUNC]]
func.func @truncExtf(%arg0: f32) -> f32 {
  %extf = arith.extf %arg0 : f32 to f64
  %trunc = arith.truncf %extf : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncExtf1
//       CHECK:  %[[EXT:.*]] = arith.extf %arg0 : bf16 to f32
//       CHECK:  %[[TRUNC:.*]] = arith.truncf %[[EXT]] : f32 to bf16
//       CHECK:  return %[[TRUNC]]
func.func @truncExtf1(%arg0: bf16) -> bf16 {
  %extf = arith.extf %arg0 : bf16 to f32
  %trunc = arith.truncf %extf : f32 to bf16
  return %trunc : bf16
}

// CHECK-LABEL: @truncExtf2
//       CHECK:  %[[ARG0:.+]]: bf16
//       CHECK:  %[[EXTF:.*]] = arith.extf %[[ARG0:.+]] : bf16 to f32
//       CHECK:  %[[TRUNCF:.*]] = arith.truncf %[[EXTF:.*]] : f32 to f16
//       CHECK:   return  %[[TRUNCF:.*]]
func.func @truncExtf2(%arg0: bf16) -> f16 {
  %extf = arith.extf %arg0 : bf16 to f32
  %trunc = arith.truncf %extf : f32 to f16
  return %trunc : f16
}

// CHECK-LABEL: @truncExtf3
//       CHECK:  %[[EXT:.*]] = arith.extf %arg0 : f32 to f64
//       CHECK:  %[[TRUNC:.*]] = arith.truncf %[[EXT]] : f64 to f16
//       CHECK:  return %[[TRUNC]]
func.func @truncExtf3(%arg0: f32) -> f16 {
  %extf = arith.extf %arg0 : f32 to f64
  %truncf = arith.truncf %extf : f64 to f16
  return %truncf : f16
}

// CHECK-LABEL: @narrowExtremaOfExtf
// CHECK-NOT: arith.extf
// CHECK-NOT: arith.truncf
// CHECK: %[[MAXIMUM:.*]] = arith.maximumf %arg0, %arg1 fastmath<nnan> : f16
// CHECK: %[[MAXNUM:.*]] = arith.maxnumf %arg0, %arg1 fastmath<nnan> : f16
// CHECK: %[[MINIMUM:.*]] = arith.minimumf %arg0, %arg1 fastmath<nnan> : f16
// CHECK: %[[MINNUM:.*]] = arith.minnumf %arg0, %arg1 fastmath<nnan> : f16
// CHECK: return %[[MAXIMUM]], %[[MAXNUM]], %[[MINIMUM]], %[[MINNUM]]
func.func @narrowExtremaOfExtf(%arg0: f16, %arg1: f16)
    -> (f16, f16, f16, f16) {
  %lhs = arith.extf %arg0 : f16 to f32
  %rhs = arith.extf %arg1 : f16 to f32
  %maximum = arith.maximumf %lhs, %rhs fastmath<nnan> : f32
  %maxnum = arith.maxnumf %lhs, %rhs fastmath<nnan> : f32
  %minimum = arith.minimumf %lhs, %rhs fastmath<nnan> : f32
  %minnum = arith.minnumf %lhs, %rhs fastmath<nnan> : f32
  %maximumTrunc = arith.truncf %maximum : f32 to f16
  %maxnumTrunc = arith.truncf %maxnum : f32 to f16
  %minimumTrunc = arith.truncf %minimum : f32 to f16
  %minnumTrunc = arith.truncf %minnum : f32 to f16
  return %maximumTrunc, %maxnumTrunc, %minimumTrunc, %minnumTrunc
      : f16, f16, f16, f16
}

// CHECK-LABEL: @narrowIntegerExtrema
// CHECK-NOT: arith.extsi
// CHECK-NOT: arith.extui
// CHECK-NOT: arith.trunci
// CHECK: %[[SMAX:.*]] = arith.maxsi %arg0, %arg1 : i8
// CHECK: %[[SMIN:.*]] = arith.minsi %arg0, %arg1 : i8
// CHECK: %[[UMAX:.*]] = arith.maxui %arg0, %arg1 : i8
// CHECK: %[[UMIN:.*]] = arith.minui %arg0, %arg1 : i8
// CHECK: return %[[SMAX]], %[[SMIN]], %[[UMAX]], %[[UMIN]]
func.func @narrowIntegerExtrema(%arg0: i8, %arg1: i8)
    -> (i8, i8, i8, i8) {
  %slhs = arith.extsi %arg0 : i8 to i32
  %srhs = arith.extsi %arg1 : i8 to i32
  %ulhs = arith.extui %arg0 : i8 to i32
  %urhs = arith.extui %arg1 : i8 to i32
  %smax = arith.maxsi %slhs, %srhs : i32
  %smin = arith.minsi %slhs, %srhs : i32
  %umax = arith.maxui %ulhs, %urhs : i32
  %umin = arith.minui %ulhs, %urhs : i32
  %smaxTrunc = arith.trunci %smax : i32 to i8
  %sminTrunc = arith.trunci %smin : i32 to i8
  %umaxTrunc = arith.trunci %umax : i32 to i8
  %uminTrunc = arith.trunci %umin : i32 to i8
  return %smaxTrunc, %sminTrunc, %umaxTrunc, %uminTrunc : i8, i8, i8, i8
}

// CHECK-LABEL: @doNotNarrowIntegerExtremumWithWideUse
// CHECK: %[[LHS:.*]] = arith.extsi %arg0 : i8 to i32
// CHECK: %[[RHS:.*]] = arith.extsi %arg1 : i8 to i32
// CHECK: %[[MAX:.*]] = arith.maxsi %[[LHS]], %[[RHS]] : i32
// CHECK: %[[TRUNC:.*]] = arith.trunci %[[MAX]] : i32 to i8
// CHECK: return %[[TRUNC]], %[[MAX]]
func.func @doNotNarrowIntegerExtremumWithWideUse(%arg0: i8, %arg1: i8)
    -> (i8, i32) {
  %lhs = arith.extsi %arg0 : i8 to i32
  %rhs = arith.extsi %arg1 : i8 to i32
  %max = arith.maxsi %lhs, %rhs : i32
  %trunc = arith.trunci %max : i32 to i8
  return %trunc, %max : i8, i32
}

// Zero extension does not preserve signed ordering across the sign boundary.
// CHECK-LABEL: @doNotNarrowSignedExtremumOfZeroExtension
// CHECK: %[[LHS:.*]] = arith.extui %arg0 : i8 to i32
// CHECK: %[[RHS:.*]] = arith.extui %arg1 : i8 to i32
// CHECK: %[[MAX:.*]] = arith.maxsi %[[LHS]], %[[RHS]] : i32
// CHECK: %[[TRUNC:.*]] = arith.trunci %[[MAX]] : i32 to i8
// CHECK: return %[[TRUNC]]
func.func @doNotNarrowSignedExtremumOfZeroExtension(
    %arg0: i8, %arg1: i8) -> i8 {
  %lhs = arith.extui %arg0 : i8 to i32
  %rhs = arith.extui %arg1 : i8 to i32
  %max = arith.maxsi %lhs, %rhs : i32
  %trunc = arith.trunci %max : i32 to i8
  return %trunc : i8
}

// CHECK-LABEL: @doNotNarrowExtremumWithWideUse
// CHECK: %[[LHS:.*]] = arith.extf %arg0 : f16 to f32
// CHECK: %[[RHS:.*]] = arith.extf %arg1 : f16 to f32
// CHECK: %[[MAXIMUM:.*]] = arith.maximumf %[[LHS]], %[[RHS]] : f32
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[MAXIMUM]] : f32 to f16
// CHECK: return %[[TRUNC]], %[[MAXIMUM]]
func.func @doNotNarrowExtremumWithWideUse(%arg0: f16, %arg1: f16)
    -> (f16, f32) {
  %lhs = arith.extf %arg0 : f16 to f32
  %rhs = arith.extf %arg1 : f16 to f32
  %maximum = arith.maximumf %lhs, %rhs : f32
  %trunc = arith.truncf %maximum : f32 to f16
  return %trunc, %maximum : f16, f32
}

// CHECK-LABEL: @doNotNarrowExtremumThroughInexactExtension
// CHECK: %[[LHS:.*]] = arith.extf %arg0 : f8E8M0FNU to f16
// CHECK: %[[RHS:.*]] = arith.extf %arg1 : f8E8M0FNU to f16
// CHECK: %[[MAXIMUM:.*]] = arith.maximumf %[[LHS]], %[[RHS]] : f16
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[MAXIMUM]] : f16 to f8E8M0FNU
// CHECK: return %[[TRUNC]]
func.func @doNotNarrowExtremumThroughInexactExtension(
    %arg0: f8E8M0FNU, %arg1: f8E8M0FNU) -> f8E8M0FNU {
  %lhs = arith.extf %arg0 : f8E8M0FNU to f16
  %rhs = arith.extf %arg1 : f8E8M0FNU to f16
  %maximum = arith.maximumf %lhs, %rhs : f16
  %trunc = arith.truncf %maximum : f16 to f8E8M0FNU
  return %trunc : f8E8M0FNU
}

// f8E4M3FNUZ has no negative zero. For two f4E2M1FN negative-zero arguments
// (bits 0x8), the wide computation returns +0 (bits 0x0) while the narrow
// computation returns -0 (bits 0x8).
// CHECK-LABEL: @doNotNarrowExtremumThroughFNUZ
// CHECK: %[[LHS:.*]] = arith.extf %arg0 : f4E2M1FN to f8E4M3FNUZ
// CHECK: %[[RHS:.*]] = arith.extf %arg1 : f4E2M1FN to f8E4M3FNUZ
// CHECK: %[[MAXIMUM:.*]] = arith.maximumf %[[LHS]], %[[RHS]] : f8E4M3FNUZ
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[MAXIMUM]] : f8E4M3FNUZ to f4E2M1FN
// CHECK: return %[[TRUNC]]
func.func @doNotNarrowExtremumThroughFNUZ(
    %arg0: f4E2M1FN, %arg1: f4E2M1FN) -> f4E2M1FN {
  %lhs = arith.extf %arg0 : f4E2M1FN to f8E4M3FNUZ
  %rhs = arith.extf %arg1 : f4E2M1FN to f8E4M3FNUZ
  %maximum = arith.maximumf %lhs, %rhs : f8E4M3FNUZ
  %trunc = arith.truncf %maximum : f8E4M3FNUZ to f4E2M1FN
  return %trunc : f4E2M1FN
}

// Extending an f8E5M2 signaling NaN (bits 0x7d) to f16 quiets it. With 1.0
// (bits 0x3c) as the other operand, the wide maxnum returns 1.0 while the
// narrow operation returns the quieted NaN (bits 0x7f).
// CHECK-LABEL: @doNotNarrowMaxNumThroughSNaNQuieting
// CHECK: %[[LHS:.*]] = arith.extf %arg0 : f8E5M2 to f16
// CHECK: %[[RHS:.*]] = arith.extf %arg1 : f8E5M2 to f16
// CHECK: %[[MAXNUM:.*]] = arith.maxnumf %[[LHS]], %[[RHS]] : f16
// CHECK: %[[MAXTRUNC:.*]] = arith.truncf %[[MAXNUM]] : f16 to f8E5M2
// CHECK: return %[[MAXTRUNC]]
func.func @doNotNarrowMaxNumThroughSNaNQuieting(
    %arg0: f8E5M2, %arg1: f8E5M2) -> f8E5M2 {
  %lhs = arith.extf %arg0 : f8E5M2 to f16
  %rhs = arith.extf %arg1 : f8E5M2 to f16
  %maxnum = arith.maxnumf %lhs, %rhs : f16
  %trunc = arith.truncf %maxnum : f16 to f8E5M2
  return %trunc : f8E5M2
}

// Extending an f8E5M2 signaling NaN (bits 0x7d) to f16 quiets it. With 1.0
// (bits 0x3c) as the other operand, the wide minnum returns 1.0 while the
// narrow operation returns the quieted NaN (bits 0x7f).
// CHECK-LABEL: @doNotNarrowMinNumThroughSNaNQuieting
// CHECK: %[[LHS:.*]] = arith.extf %arg0 : f8E5M2 to f16
// CHECK: %[[RHS:.*]] = arith.extf %arg1 : f8E5M2 to f16
// CHECK: %[[MINNUM:.*]] = arith.minnumf %[[LHS]], %[[RHS]] : f16
// CHECK: %[[MINTRUNC:.*]] = arith.truncf %[[MINNUM]] : f16 to f8E5M2
// CHECK: return %[[MINTRUNC]]
func.func @doNotNarrowMinNumThroughSNaNQuieting(
    %arg0: f8E5M2, %arg1: f8E5M2) -> f8E5M2 {
  %lhs = arith.extf %arg0 : f8E5M2 to f16
  %rhs = arith.extf %arg1 : f8E5M2 to f16
  %minnum = arith.minnumf %lhs, %rhs : f16
  %trunc = arith.truncf %minnum : f16 to f8E5M2
  return %trunc : f8E5M2
}

// The same representational differences also prevent folding the bare
// truncf(extf(x)) round trips.
// CHECK-LABEL: @doNotFoldFNUZRoundTrip
// CHECK: %[[EXT:.*]] = arith.extf %arg0 : f4E2M1FN to f8E4M3FNUZ
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[EXT]] : f8E4M3FNUZ to f4E2M1FN
// CHECK: return %[[TRUNC]]
func.func @doNotFoldFNUZRoundTrip(%arg0: f4E2M1FN) -> f4E2M1FN {
  %ext = arith.extf %arg0 : f4E2M1FN to f8E4M3FNUZ
  %trunc = arith.truncf %ext : f8E4M3FNUZ to f4E2M1FN
  return %trunc : f4E2M1FN
}

// CHECK-LABEL: @doNotFoldSNaNRoundTrip
// CHECK: %[[EXT:.*]] = arith.extf %arg0 : f8E5M2 to f16
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[EXT]] : f16 to f8E5M2
// CHECK: return %[[TRUNC]]
func.func @doNotFoldSNaNRoundTrip(%arg0: f8E5M2) -> f8E5M2 {
  %ext = arith.extf %arg0 : f8E5M2 to f16
  %trunc = arith.truncf %ext : f16 to f8E5M2
  return %trunc : f8E5M2
}

// CHECK-LABEL: @truncSitofp
//       CHECK:     %[[SITOFP:.*]] = arith.sitofp %[[ARG0:.*]] : i32 to f32
//       CHECK-NOT: truncf
//       CHECK:     return %[[SITOFP]]
func.func @truncSitofp(%arg0: i32) -> f32 {
  %sitofp = arith.sitofp %arg0 : i32 to f64
  %trunc = arith.truncf %sitofp : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncSitofpConstrained
//       CHECK: truncf
func.func @truncSitofpConstrained(%arg0: i32) -> f32 {
  %sitofp = arith.sitofp %arg0 : i32 to f64
  %trunc = arith.truncf %sitofp to_nearest_even : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncUitofp
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] : i32 to f32
//       CHECK-NOT: truncf
//       CHECK:     return %[[UITOFP]]
func.func @truncUitofp(%arg0: i32) -> f32 {
  %uitofp = arith.uitofp %arg0 : i32 to f64
  %trunc = arith.truncf %uitofp : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncUitofp_nneg
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] nneg : i32 to f32
//       CHECK-NOT: truncf
//       CHECK:     return %[[UITOFP]]
func.func @truncUitofp_nneg(%arg0: i32) -> f32 {
  %uitofp = arith.uitofp %arg0 nneg : i32 to f64
  %trunc = arith.truncf %uitofp : f64 to f32
  return %trunc : f32
}

// i64 does not fit the f64 mantissa, so the two roundings must be kept.
// CHECK-LABEL: @truncSitofpInexact
//       CHECK:     %[[SITOFP:.*]] = arith.sitofp %[[ARG0:.*]] : i64 to f64
//       CHECK:     %[[TRUNCF:.*]] = arith.truncf %[[SITOFP]] : f64 to f32
//       CHECK:     return %[[TRUNCF]]
func.func @truncSitofpInexact(%arg0: i64) -> f32 {
  %sitofp = arith.sitofp %arg0 : i64 to f64
  %trunc = arith.truncf %sitofp : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncUitofpInexact
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] : i64 to f64
//       CHECK:     %[[TRUNCF:.*]] = arith.truncf %[[UITOFP]] : f64 to f32
//       CHECK:     return %[[TRUNCF]]
func.func @truncUitofpInexact(%arg0: i64) -> f32 {
  %uitofp = arith.uitofp %arg0 : i64 to f64
  %trunc = arith.truncf %uitofp : f64 to f32
  return %trunc : f32
}

// A signed i54 has 53 magnitude bits, which exactly fit the f64 mantissa.
// CHECK-LABEL: @truncSitofpExactBoundary
//       CHECK:     %[[SITOFP:.*]] = arith.sitofp %[[ARG0:.*]] : i54 to f32
//       CHECK-NOT: truncf
//       CHECK:     return %[[SITOFP]]
func.func @truncSitofpExactBoundary(%arg0: i54) -> f32 {
  %sitofp = arith.sitofp %arg0 : i54 to f64
  %trunc = arith.truncf %sitofp : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncSitofpInexactBoundary
//       CHECK:     arith.sitofp %{{.*}} : i55 to f64
//       CHECK:     arith.truncf
func.func @truncSitofpInexactBoundary(%arg0: i55) -> f32 {
  %sitofp = arith.sitofp %arg0 : i55 to f64
  %trunc = arith.truncf %sitofp : f64 to f32
  return %trunc : f32
}

// An unsigned i53 fits the f64 mantissa, an unsigned i54 does not.
// CHECK-LABEL: @truncUitofpExactBoundary
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] : i53 to f32
//       CHECK-NOT: truncf
//       CHECK:     return %[[UITOFP]]
func.func @truncUitofpExactBoundary(%arg0: i53) -> f32 {
  %uitofp = arith.uitofp %arg0 : i53 to f64
  %trunc = arith.truncf %uitofp : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncUitofpInexactBoundary
//       CHECK:     arith.uitofp %{{.*}} : i54 to f64
//       CHECK:     arith.truncf
func.func @truncUitofpInexactBoundary(%arg0: i54) -> f32 {
  %uitofp = arith.uitofp %arg0 : i54 to f64
  %trunc = arith.truncf %uitofp : f64 to f32
  return %trunc : f32
}

// CHECK-LABEL: @truncSitofpExactVector
//       CHECK:     %[[SITOFP:.*]] = arith.sitofp %[[ARG0:.*]] : vector<2xi32> to vector<2xf32>
//       CHECK-NOT: truncf
//       CHECK:     return %[[SITOFP]]
func.func @truncSitofpExactVector(%arg0: vector<2xi32>) -> vector<2xf32> {
  %sitofp = arith.sitofp %arg0 : vector<2xi32> to vector<2xf64>
  %trunc = arith.truncf %sitofp : vector<2xf64> to vector<2xf32>
  return %trunc : vector<2xf32>
}

// CHECK-LABEL: @truncSitofpInexactVector
//       CHECK:     arith.sitofp %{{.*}} : vector<2xi64> to vector<2xf64>
//       CHECK:     arith.truncf
func.func @truncSitofpInexactVector(%arg0: vector<2xi64>) -> vector<2xf32> {
  %sitofp = arith.sitofp %arg0 : vector<2xi64> to vector<2xf64>
  %trunc = arith.truncf %sitofp : vector<2xf64> to vector<2xf32>
  return %trunc : vector<2xf32>
}

// f8E8M0FNU has no zero, so not even an i1 converts exactly.
// CHECK-LABEL: @truncUitofpNoZero
//       CHECK:     arith.uitofp %{{.*}} : i1 to f8E8M0FNU
//       CHECK:     arith.truncf
func.func @truncUitofpNoZero(%arg0: i1) -> f6E3M2FN {
  %uitofp = arith.uitofp %arg0 : i1 to f8E8M0FNU
  %trunc = arith.truncf %uitofp : f8E8M0FNU to f6E3M2FN
  return %trunc : f6E3M2FN
}

// f8E5M3FNU has no negative values, so sitofp is not exact but uitofp is.
// CHECK-LABEL: @truncSitofpUnsignedFloat
//       CHECK:     arith.sitofp %{{.*}} : i2 to f8E5M3FNU
//       CHECK:     arith.truncf
func.func @truncSitofpUnsignedFloat(%arg0: i2) -> f6E2M3FN {
  %sitofp = arith.sitofp %arg0 : i2 to f8E5M3FNU
  %trunc = arith.truncf %sitofp : f8E5M3FNU to f6E2M3FN
  return %trunc : f6E2M3FN
}

// CHECK-LABEL: @truncUitofpUnsignedFloat
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] : i2 to f6E2M3FN
//       CHECK-NOT: truncf
//       CHECK:     return %[[UITOFP]]
func.func @truncUitofpUnsignedFloat(%arg0: i2) -> f6E2M3FN {
  %uitofp = arith.uitofp %arg0 : i2 to f8E5M3FNU
  %trunc = arith.truncf %uitofp : f8E5M3FNU to f6E2M3FN
  return %trunc : f6E2M3FN
}

// CHECK-LABEL: @sitofpExtsi
//       CHECK:     %[[SITOFP:.*]] = arith.sitofp %[[ARG0:.*]] : i8 to bf16
//       CHECK:     return %[[SITOFP]]
func.func @sitofpExtsi(%arg0: i8) -> bf16 {
  %extsi = arith.extsi %arg0 : i8 to i32
  %sitofp = arith.sitofp %extsi : i32 to bf16
  return %sitofp : bf16
}

// CHECK-LABEL: @sitofpExtui
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] : i4 to bf16
//       CHECK-NOT: sitofp
//       CHECK:     return %[[UITOFP]]
func.func @sitofpExtui(%arg0: i4) -> bf16 {
  %extui = arith.extui %arg0 : i4 to i8
  %sitofp = arith.sitofp %extui : i8 to bf16
  return %sitofp : bf16
}

// CHECK-LABEL: @uitofpExtui
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] : i8 to bf16
//       CHECK:     return %[[UITOFP]]
func.func @uitofpExtui(%arg0: i8) -> bf16 {
  %extui = arith.extui %arg0 : i8 to i32
  %uitofp = arith.uitofp %extui : i32 to bf16
  return %uitofp : bf16
}

// CHECK-LABEL: @sitofpExtui_nneg
//       CHECK:     %[[UITOFP:.*]] = arith.uitofp %[[ARG0:.*]] nneg : i4 to bf16
//       CHECK:     return %[[UITOFP]]
func.func @sitofpExtui_nneg(%arg0: i4) -> bf16 {
  %extui = arith.extui %arg0 nneg : i4 to i8
  %sitofp = arith.sitofp %extui : i8 to bf16
  return %sitofp : bf16
}
// This may happen when extending f8E5M2FNUZ to f16.

// CHECK-LABEL: @truncConstant
//       CHECK:   %[[cres:.+]] = arith.constant -2 : i16
//       CHECK:   return %[[cres]]
func.func @truncConstant(%arg0: i8) -> i16 {
  %c-2 = arith.constant -2 : i32
  %tr = arith.trunci %c-2 : i32 to i16
  return %tr : i16
}

// CHECK-LABEL: @truncExtui
//       CHECK-NOT:  trunci
//       CHECK:   return  %arg0
func.func @truncExtui(%arg0: i32) -> i32 {
  %extui = arith.extui %arg0 : i32 to i64
  %trunci = arith.trunci %extui : i64 to i32
  return %trunci : i32
}

// CHECK-LABEL: @truncExtui2
//       CHECK:  %[[ARG0:.+]]: i32
//       CHECK:  %[[CST:.*]] = arith.trunci %[[ARG0:.+]] : i32 to i16
//       CHECK:   return  %[[CST:.*]]
func.func @truncExtui2(%arg0: i32) -> i16 {
  %extui = arith.extui %arg0 : i32 to i64
  %trunci = arith.trunci %extui : i64 to i16
  return %trunci : i16
}

// CHECK-LABEL: @truncExtui3
//       CHECK:  %[[ARG0:.+]]: i8
//       CHECK:  %[[CST:.*]] = arith.extui %[[ARG0:.+]] : i8 to i16
//       CHECK:   return  %[[CST:.*]] : i16
func.func @truncExtui3(%arg0: i8) -> i16 {
  %extui = arith.extui %arg0 : i8 to i32
  %trunci = arith.trunci %extui : i32 to i16
  return %trunci : i16
}

// CHECK-LABEL: @truncExtui3_nneg
//       CHECK:  %[[ARG0:.+]]: i8
//       CHECK:  %[[CST:.*]] = arith.extui %[[ARG0:.+]] nneg : i8 to i16
//       CHECK:   return  %[[CST:.*]] : i16
func.func @truncExtui3_nneg(%arg0: i8) -> i16 {
  %extui = arith.extui %arg0 nneg : i8 to i32
  %trunci = arith.trunci %extui : i32 to i16
  return %trunci : i16
}

// CHECK-LABEL: @truncExtuiVector
//       CHECK:  %[[ARG0:.+]]: vector<2xi32>
//       CHECK:  %[[CST:.*]] = arith.trunci %[[ARG0:.+]] : vector<2xi32> to vector<2xi16>
//       CHECK:   return  %[[CST:.*]]
func.func @truncExtuiVector(%arg0: vector<2xi32>) -> vector<2xi16> {
  %extsi = arith.extui %arg0 : vector<2xi32> to vector<2xi64>
  %trunci = arith.trunci %extsi : vector<2xi64> to vector<2xi16>
  return %trunci : vector<2xi16>
}

// CHECK-LABEL: @truncExtsi
//       CHECK-NOT:  trunci
//       CHECK:   return  %arg0
func.func @truncExtsi(%arg0: i32) -> i32 {
  %extsi = arith.extsi %arg0 : i32 to i64
  %trunci = arith.trunci %extsi : i64 to i32
  return %trunci : i32
}

// CHECK-LABEL: @truncExtsi2
//       CHECK:  %[[ARG0:.+]]: i32
//       CHECK:  %[[CST:.*]] = arith.trunci %[[ARG0:.+]] : i32 to i16
//       CHECK:   return  %[[CST:.*]]
func.func @truncExtsi2(%arg0: i32) -> i16 {
  %extsi = arith.extsi %arg0 : i32 to i64
  %trunci = arith.trunci %extsi : i64 to i16
  return %trunci : i16
}

// CHECK-LABEL: @truncExtsi3
//       CHECK:  %[[ARG0:.+]]: i8
//       CHECK:  %[[CST:.*]] = arith.extsi %[[ARG0:.+]] : i8 to i16
//       CHECK:   return  %[[CST:.*]] : i16
func.func @truncExtsi3(%arg0: i8) -> i16 {
  %extsi = arith.extsi %arg0 : i8 to i32
  %trunci = arith.trunci %extsi : i32 to i16
  return %trunci : i16
}

// CHECK-LABEL: @truncExtsiVector
//       CHECK:  %[[ARG0:.+]]: vector<2xi32>
//       CHECK:  %[[CST:.*]] = arith.trunci %[[ARG0:.+]] : vector<2xi32> to vector<2xi16>
//       CHECK:   return  %[[CST:.*]]
func.func @truncExtsiVector(%arg0: vector<2xi32>) -> vector<2xi16> {
  %extsi = arith.extsi %arg0 : vector<2xi32> to vector<2xi64>
  %trunci = arith.trunci %extsi : vector<2xi64> to vector<2xi16>
  return %trunci : vector<2xi16>
}

// CHECK-LABEL: @truncConstantSplat
//       CHECK:   %[[cres:.+]] = arith.constant dense<-2> : vector<4xi8>
//       CHECK:   return %[[cres]]
func.func @truncConstantSplat() -> vector<4xi8> {
  %c-2 = arith.constant -2 : i16
  %splat = vector.broadcast %c-2 : i16 to vector<4xi16>
  %trunc = arith.trunci %splat : vector<4xi16> to vector<4xi8>
  return %trunc : vector<4xi8>
}

// CHECK-LABEL: @truncConstantVector
//       CHECK:   %[[cres:.+]] = arith.constant dense<[1, 3, 5, 7]> : vector<4xi8>
//       CHECK:   return %[[cres]]
func.func @truncConstantVector() -> vector<4xi8> {
  %vector = arith.constant dense<[1, 3, 5, 7]> : vector<4xi16>
  %trunc = arith.trunci %vector : vector<4xi16> to vector<4xi8>
  return %trunc : vector<4xi8>
}

// CHECK-LABEL: @truncTrunc
//       CHECK:   %[[cres:.+]] = arith.trunci %arg0 : i64 to i8
//       CHECK:   return %[[cres]]
func.func @truncTrunc(%arg0: i64) -> i8 {
  %tr1 = arith.trunci %arg0 : i64 to i32
  %tr2 = arith.trunci %tr1 : i32 to i8
  return %tr2 : i8
}

// The first truncation may discard nonzero bits. For example, 65537 truncates
// to 1 without poison, but a direct flagged truncation would produce poison.
// CHECK-LABEL: @truncTruncDropFlags(
//  CHECK-SAME:   %[[ARG:.*]]: i32
//  CHECK-NEXT:   %[[RES:.*]] = arith.trunci %[[ARG]] : i32 to i8
//  CHECK-NEXT:   return %[[RES]] : i8
func.func @truncTruncDropFlags(%arg0: i32) -> i8 {
  %tr1 = arith.trunci %arg0 : i32 to i16
  %tr2 = arith.trunci %tr1 overflow<nsw, nuw> : i16 to i8
  return %tr2 : i8
}

// CHECK-LABEL: @truncTruncNsw(
//  CHECK-SAME:   %[[ARG:.*]]: i32
//  CHECK-NEXT:   %[[RES:.*]] = arith.trunci %[[ARG]] overflow<nsw> : i32 to i8
//  CHECK-NEXT:   return %[[RES]] : i8
func.func @truncTruncNsw(%arg0: i32) -> i8 {
  %tr1 = arith.trunci %arg0 overflow<nsw> : i32 to i16
  %tr2 = arith.trunci %tr1 overflow<nsw, nuw> : i16 to i8
  return %tr2 : i8
}

// CHECK-LABEL: @truncTruncNuw(
//  CHECK-SAME:   %[[ARG:.*]]: i32
//  CHECK-NEXT:   %[[RES:.*]] = arith.trunci %[[ARG]] overflow<nuw> : i32 to i8
//  CHECK-NEXT:   return %[[RES]] : i8
func.func @truncTruncNuw(%arg0: i32) -> i8 {
  %tr1 = arith.trunci %arg0 overflow<nuw> : i32 to i16
  %tr2 = arith.trunci %tr1 overflow<nsw, nuw> : i16 to i8
  return %tr2 : i8
}

// CHECK-LABEL: @truncTruncBothFlags(
//  CHECK-SAME:   %[[ARG:.*]]: i32
//  CHECK-NEXT:   %[[RES:.*]] = arith.trunci %[[ARG]] overflow<nsw, nuw> : i32 to i8
//  CHECK-NEXT:   return %[[RES]] : i8
func.func @truncTruncBothFlags(%arg0: i32) -> i8 {
  %tr1 = arith.trunci %arg0 overflow<nsw, nuw> : i32 to i16
  %tr2 = arith.trunci %tr1 overflow<nsw, nuw> : i16 to i8
  return %tr2 : i8
}

// CHECK-LABEL: @truncTruncDisjointFlags(
//  CHECK-SAME:   %[[ARG:.*]]: i32
//  CHECK-NEXT:   %[[RES:.*]] = arith.trunci %[[ARG]] : i32 to i8
//  CHECK-NEXT:   return %[[RES]] : i8
func.func @truncTruncDisjointFlags(%arg0: i32) -> i8 {
  %tr1 = arith.trunci %arg0 overflow<nsw> : i32 to i16
  %tr2 = arith.trunci %tr1 overflow<nuw> : i16 to i8
  return %tr2 : i8
}

// CHECK-LABEL: @truncFPConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : bf16
//       CHECK:   return %[[cres]]
func.func @truncFPConstant() -> bf16 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.truncf %cst : f32 to bf16
  return %0 : bf16
}

// CHECK-LABEL: @truncFPToNearestEvenConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : bf16
//       CHECK:   return %[[cres]]
func.func @truncFPToNearestEvenConstant() -> bf16 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.truncf %cst to_nearest_even : f32 to bf16
  return %0 : bf16
}

// CHECK-LABEL: @truncFPDownwardConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : bf16
//       CHECK:   return %[[cres]]
func.func @truncFPDownwardConstant() -> bf16 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.truncf %cst downward : f32 to bf16
  return %0 : bf16
}

// CHECK-LABEL: @truncFPUpwardConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : bf16
//       CHECK:   return %[[cres]]
func.func @truncFPUpwardConstant() -> bf16 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.truncf %cst upward : f32 to bf16
  return %0 : bf16
}

// CHECK-LABEL: @truncFPTowardZeroConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : bf16
//       CHECK:   return %[[cres]]
func.func @truncFPTowardZeroConstant() -> bf16 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.truncf %cst toward_zero : f32 to bf16
  return %0 : bf16
}

// CHECK-LABEL: @truncFPToNearestAwayConstant
//       CHECK:   %[[cres:.+]] = arith.constant 1.000000e+00 : bf16
//       CHECK:   return %[[cres]]
func.func @truncFPToNearestAwayConstant() -> bf16 {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = arith.truncf %cst to_nearest_away : f32 to bf16
  return %0 : bf16
}

// CHECK-LABEL: @truncFPVectorConstant
//       CHECK:   %[[cres:.+]] = arith.constant dense<[0.000000e+00, 1.000000e+00]> : vector<2xbf16>
//       CHECK:   return %[[cres]]
func.func @truncFPVectorConstant() -> vector<2xbf16> {
  %cst = arith.constant dense<[0.000000e+00, 1.000000e+00]> : vector<2xf32>
  %0 = arith.truncf %cst : vector<2xf32> to vector<2xbf16>
  return %0 : vector<2xbf16>
}

// Test that cases with rounding are NOT propagated
// CHECK-LABEL: @truncFPConstantRounding
//       CHECK:   arith.constant 1.444000e+25 : f32
//       CHECK:   truncf
func.func @truncFPConstantRounding() -> bf16 {
  %cst = arith.constant 1.444000e+25 : f32
  %0 = arith.truncf %cst : f32 to bf16
  return %0 : bf16
}

// f8E8M0FNU has no encoding for a negative value, so this conversion is not
// lossless and is NOT folded. It used to fold, and printing the result of the
// fold asserted in APFloat.
// CHECK-LABEL: @truncFPConstantE8M0Negative
//       CHECK:   arith.constant -2.000000e+00 : f32
//       CHECK:   truncf
func.func @truncFPConstantE8M0Negative() -> f8E8M0FNU {
  %cst = arith.constant -2.000000e+00 : f32
  %0 = arith.truncf %cst : f32 to f8E8M0FNU
  return %0 : f8E8M0FNU
}

// It has no encoding for zero either: the 0x00 pattern is 2^-127. Folding used
// to produce that value silently, while the expansion in ExpandOps.cpp reads
// the same pattern back as 0.0.
// CHECK-LABEL: @truncFPConstantE8M0Zero
//       CHECK:   arith.constant 0.000000e+00 : f32
//       CHECK:   truncf
func.func @truncFPConstantE8M0Zero() -> f8E8M0FNU {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = arith.truncf %cst : f32 to f8E8M0FNU
  return %0 : f8E8M0FNU
}

// A format without a sign (f8E8M0FNU, f8E5M3FNU) has no negative values: a
// negative NaN or a negative overflow is NOT folded into one.
// CHECK-LABEL: @truncFPNegToUnsignedNoFold
// CHECK-COUNT-4:   arith.truncf
func.func @truncFPNegToUnsignedNoFold()
    -> (f8E8M0FNU, f8E8M0FNU, f8E8M0FNU, f8E5M3FNU) {
  %nan = arith.constant 0xFFC00000 : f32
  %ovf = arith.constant -3.000000e+38 : f32
  %0 = arith.truncf %nan : f32 to f8E8M0FNU
  %1 = arith.truncf %ovf : f32 to f8E8M0FNU
  %2 = arith.truncf %ovf downward : f32 to f8E8M0FNU
  %3 = arith.truncf %nan : f32 to f8E5M3FNU
  return %0, %1, %2, %3 : f8E8M0FNU, f8E8M0FNU, f8E8M0FNU, f8E5M3FNU
}

// Non-negative values still fold.
// CHECK-LABEL: @truncFPPosToUnsignedFolds
//   CHECK-NOT:   arith.truncf
//   CHECK-DAG:   arith.constant 2.000000e+00 : f8E8M0FNU
//   CHECK-DAG:   arith.constant 0.000000e+00 : f8E5M3FNU
//   CHECK-NOT:   arith.truncf
//       CHECK:   return
func.func @truncFPPosToUnsignedFolds() -> (f8E8M0FNU, f8E5M3FNU) {
  %two = arith.constant 2.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %0 = arith.truncf %two : f32 to f8E8M0FNU
  %1 = arith.truncf %zero : f32 to f8E5M3FNU
  return %0, %1 : f8E8M0FNU, f8E5M3FNU
}

// arith.convertf goes through the same fold: a negative NaN is NOT folded into
// a format without a sign either.
// CHECK-LABEL: @convertFPNegNaNToUnsignedNoFold
// CHECK-COUNT-2:   arith.convertf
func.func @convertFPNegNaNToUnsignedNoFold() -> (f8E5M3FNU, f8E8M0FNU) {
  %nan = arith.constant 0xFF : f8E4M3FN
  %0 = arith.convertf %nan : f8E4M3FN to f8E5M3FNU
  %1 = arith.convertf %nan : f8E4M3FN to f8E8M0FNU
  return %0, %1 : f8E5M3FNU, f8E8M0FNU
}

// The negation of an f8E8M0FNU value is not representable, so it is NOT
// folded. Folding used to create a negative f8E8M0FNU attribute, and printing
// it asserted in APFloat.
// CHECK-LABEL: @negfConstantE8M0
//       CHECK:   %[[CST:.+]] = arith.constant 2.000000e+00 : f8E8M0FNU
//       CHECK:   %[[RES:.+]] = arith.negf %[[CST]] : f8E8M0FNU
//       CHECK:   return %[[RES]]
func.func @negfConstantE8M0() -> f8E8M0FNU {
  %cst = arith.constant 2.000000e+00 : f8E8M0FNU
  %0 = arith.negf %cst : f8E8M0FNU
  return %0 : f8E8M0FNU
}

// A negative difference of f8E8M0FNU values is not representable, so it is
// NOT folded. Folding used to assert in APFloat::subtract.
// CHECK-LABEL: @subfConstantE8M0Negative
//   CHECK-DAG:   %[[LHS:.+]] = arith.constant 2.000000e+00 : f8E8M0FNU
//   CHECK-DAG:   %[[RHS:.+]] = arith.constant 4.000000e+00 : f8E8M0FNU
//       CHECK:   %[[RES:.+]] = arith.subf %[[LHS]], %[[RHS]] : f8E8M0FNU
//       CHECK:   return %[[RES]]
func.func @subfConstantE8M0Negative() -> f8E8M0FNU {
  %lhs = arith.constant 2.000000e+00 : f8E8M0FNU
  %rhs = arith.constant 4.000000e+00 : f8E8M0FNU
  %0 = arith.subf %lhs, %rhs : f8E8M0FNU
  return %0 : f8E8M0FNU
}

// A non-negative difference is still folded.
// CHECK-LABEL: @subfConstantE8M0
//       CHECK:   %[[CST:.+]] = arith.constant 2.000000e+00 : f8E8M0FNU
//       CHECK:   return %[[CST]]
func.func @subfConstantE8M0() -> f8E8M0FNU {
  %lhs = arith.constant 4.000000e+00 : f8E8M0FNU
  %rhs = arith.constant 2.000000e+00 : f8E8M0FNU
  %0 = arith.subf %lhs, %rhs : f8E8M0FNU
  return %0 : f8E8M0FNU
}

// A negative integer is not representable in f8E8M0FNU, so it is NOT folded.
// Folding used to create a negative f8E8M0FNU attribute, and printing it
// asserted in APFloat.
// CHECK-LABEL: @sitofpConstantE8M0Negative
//       CHECK:   %[[CST:.+]] = arith.constant -4 : i32
//       CHECK:   %[[RES:.+]] = arith.sitofp %[[CST]] : i32 to f8E8M0FNU
//       CHECK:   return %[[RES]]
func.func @sitofpConstantE8M0Negative() -> f8E8M0FNU {
  %cst = arith.constant -4 : i32
  %0 = arith.sitofp %cst : i32 to f8E8M0FNU
  return %0 : f8E8M0FNU
}

// A positive integer is still folded.
// CHECK-LABEL: @sitofpConstantE8M0
//       CHECK:   %[[CST:.+]] = arith.constant 4.000000e+00 : f8E8M0FNU
//       CHECK:   return %[[CST]]
func.func @sitofpConstantE8M0() -> f8E8M0FNU {
  %cst = arith.constant 4 : i32
  %0 = arith.sitofp %cst : i32 to f8E8M0FNU
  return %0 : f8E8M0FNU
}

// Unlike arith.scaling_extf, this divides by 2^scale: 6.0 / 2^1.
// CHECK-LABEL: @scalingTruncFConstant
//       CHECK:   %[[cres:.+]] = arith.constant 3.000000e+00 : f4E2M1FN
//       CHECK:   return %[[cres]]
func.func @scalingTruncFConstant() -> f4E2M1FN {
  %in = arith.constant 6.000000e+00 : f32
  %scale = arith.constant 2.000000e+00 : f8E8M0FNU
  %0 = arith.scaling_truncf %in, %scale : f32, f8E8M0FNU to f4E2M1FN
  return %0 : f4E2M1FN
}

// CHECK-LABEL: @scalingTruncFVectorConstant
//       CHECK:   %[[cres:.+]] = arith.constant dense<[3.000000e+00, 4.000000e+00]> : vector<2xf4E2M1FN>
//       CHECK:   return %[[cres]]
func.func @scalingTruncFVectorConstant() -> vector<2xf4E2M1FN> {
  %in = arith.constant dense<[6.000000e+00, 8.000000e+00]> : vector<2xf32>
  %scale = arith.constant dense<2.000000e+00> : vector<2xf8E8M0FNU>
  %0 = arith.scaling_truncf %in, %scale : vector<2xf32>, vector<2xf8E8M0FNU> to vector<2xf4E2M1FN>
  return %0 : vector<2xf4E2M1FN>
}

// CHECK-LABEL: @scalingTruncFDownwardConstant
//       CHECK:   %[[cres:.+]] = arith.constant 3.000000e+00 : f4E2M1FN
//       CHECK:   return %[[cres]]
func.func @scalingTruncFDownwardConstant() -> f4E2M1FN {
  %in = arith.constant 6.000000e+00 : f32
  %scale = arith.constant 2.000000e+00 : f8E8M0FNU
  %0 = arith.scaling_truncf %in, %scale downward : f32, f8E8M0FNU to f4E2M1FN
  return %0 : f4E2M1FN
}

// Test that cases with rounding are NOT propagated: 5.0 is not representable
// in f4E2M1FN, whose values step 0, 0.5, 1, 1.5, 2, 3, 4, 6.
// CHECK-LABEL: @scalingTruncFConstantRounding
//       CHECK:   arith.scaling_truncf
func.func @scalingTruncFConstantRounding() -> f4E2M1FN {
  %in = arith.constant 5.000000e+00 : f32
  %scale = arith.constant 1.000000e+00 : f8E8M0FNU
  %0 = arith.scaling_truncf %in, %scale : f32, f8E8M0FNU to f4E2M1FN
  return %0 : f4E2M1FN
}

// CHECK-LABEL: @scalingTruncFNaNScaleConstant
//       CHECK:   %[[cres:.+]] = arith.constant 0x7E00 : f16
//       CHECK:   return %[[cres]]
func.func @scalingTruncFNaNScaleConstant() -> f16 {
  %in = arith.constant 6.000000e+00 : f32
  %scale = arith.constant 0xFF : f8E8M0FNU
  %0 = arith.scaling_truncf %in, %scale : f32, f8E8M0FNU to f16
  return %0 : f16
}

// Test that a NaN scale is NOT folded when the result type cannot hold a NaN:
// f4E2M1FN is finite-only.
// CHECK-LABEL: @scalingTruncFNaNScaleFiniteOnlyResult
//       CHECK:   arith.scaling_truncf
func.func @scalingTruncFNaNScaleFiniteOnlyResult() -> f4E2M1FN {
  %in = arith.constant 6.000000e+00 : f32
  %scale = arith.constant 0xFF : f8E8M0FNU
  %0 = arith.scaling_truncf %in, %scale : f32, f8E8M0FNU to f4E2M1FN
  return %0 : f4E2M1FN
}

// CHECK-LABEL: @scalingTruncFPoisonInput
//       CHECK:   %[[cres:.+]] = ub.poison : f4E2M1FN
//       CHECK:   return %[[cres]]
func.func @scalingTruncFPoisonInput(%scale: f8E8M0FNU) -> f4E2M1FN {
  %in = ub.poison : f32
  %0 = arith.scaling_truncf %in, %scale : f32, f8E8M0FNU to f4E2M1FN
  return %0 : f4E2M1FN
}

// CHECK-LABEL: @tripleAddAdd
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] : index
//       CHECK:   return %[[add]]
func.func @tripleAddAdd(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.addi %c17, %arg0 : index
  %add2 = arith.addi %c42, %add1 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleAddAddOvf1
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleAddAddOvf1(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.addi %c17, %arg0 overflow<nsw, nuw> : index
  %add2 = arith.addi %c42, %add1 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @tripleAddAddOvf2
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] : index
//       CHECK:   return %[[add]]
func.func @tripleAddAddOvf2(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.addi %c17, %arg0 overflow<nsw> : index
  %add2 = arith.addi %c42, %add1 overflow<nuw> : index
  return %add2 : index
}


// CHECK-LABEL: @foldSubXX_tensor
//       CHECK:   %[[c0:.+]] = arith.constant dense<0> : tensor<10xi32>
//       CHECK:   %[[sub:.+]] = arith.subi
//       CHECK:   return %[[c0]], %[[sub]]
func.func @foldSubXX_tensor(%static : tensor<10xi32>, %dyn : tensor<?x?xi32>) -> (tensor<10xi32>, tensor<?x?xi32>) {
  %static_sub = arith.subi %static, %static : tensor<10xi32>
  %dyn_sub = arith.subi %dyn, %dyn : tensor<?x?xi32>
  return %static_sub, %dyn_sub : tensor<10xi32>, tensor<?x?xi32>
}

// CHECK-LABEL: @foldSubXX_vector
//       CHECK-DAG:  %[[c0:.+]] = arith.constant dense<0> : vector<8xi32>
//       CHECK-DAG:  %[[c0_scalable:.+]] = arith.constant dense<0> : vector<[4]xi32>
//       CHECK:   return %[[c0]], %[[c0_scalable]]
func.func @foldSubXX_vector(%static : vector<8xi32>, %dyn : vector<[4]xi32>) -> (vector<8xi32>, vector<[4]xi32>) {
  %static_sub = arith.subi %static, %static : vector<8xi32>
  %dyn_sub = arith.subi %dyn, %dyn : vector<[4]xi32>
  return %static_sub, %dyn_sub : vector<8xi32>, vector<[4]xi32>
}

// CHECK-LABEL: @tripleAddSub0
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 : index
//       CHECK:   return %[[add]]
func.func @tripleAddSub0(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %c17, %arg0 : index
  %add2 = arith.addi %c42, %add1 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleAddSub0Ovf
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleAddSub0Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %c17, %arg0 overflow<nsw, nuw> : index
  %add2 = arith.addi %c42, %add1 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @tripleAddSub1
//       CHECK:   %[[cres:.+]] = arith.constant 25 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] : index
//       CHECK:   return %[[add]]
func.func @tripleAddSub1(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %arg0, %c17 : index
  %add2 = arith.addi %c42, %add1 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleAddSub1Ovf
//       CHECK:   %[[cres:.+]] = arith.constant 25 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleAddSub1Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %arg0, %c17 overflow<nsw, nuw> : index
  %add2 = arith.addi %c42, %add1 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubAdd0
//       CHECK:   %[[cres:.+]] = arith.constant 25 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 : index
//       CHECK:   return %[[add]]
func.func @tripleSubAdd0(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.addi %c17, %arg0 : index
  %add2 = arith.subi %c42, %add1 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubAdd0Ovf
//       CHECK:   %[[cres:.+]] = arith.constant 25 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleSubAdd0Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.addi %c17, %arg0 overflow<nsw, nuw> : index
  %add2 = arith.subi %c42, %add1 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubAdd1
//       CHECK:   %[[cres:.+]] = arith.constant -25 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] : index
//       CHECK:   return %[[add]]
func.func @tripleSubAdd1(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.addi %c17, %arg0 : index
  %add2 = arith.subi %add1, %c42 : index
  return %add2 : index
}

// CHECK-LABEL: @subSub0
//       CHECK:   %[[c0:.+]] = arith.constant 0 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[c0]], %arg1 : index
//       CHECK:   return %[[add]]
func.func @subSub0(%arg0: index, %arg1: index) -> index {
  %sub1 = arith.subi %arg0, %arg1 : index
  %sub2 = arith.subi %sub1, %arg0 : index
  return %sub2 : index
}

// CHECK-LABEL: @subSub1
// CHECK-SAME:    %[[ARG0:.*]]: index,
// CHECK-SAME:    %[[ARG1:.*]]: index)
//      CHECK:    return %[[ARG1]] : index
func.func @subSub1(%arg0: index, %arg1: index) -> index {
  %sub1 = arith.subi %arg0, %arg1 : index
  %sub2 = arith.subi %arg0, %sub1 : index
  return %sub2 : index
}

// CHECK-LABEL: @subSub0Ovf
//       CHECK:   %[[c0:.+]] = arith.constant 0 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[c0]], %arg1 overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @subSub0Ovf(%arg0: index, %arg1: index) -> index {
  %sub1 = arith.subi %arg0, %arg1 overflow<nsw, nuw> : index
  %sub2 = arith.subi %sub1, %arg0 overflow<nsw, nuw> : index
  return %sub2 : index
}

// CHECK-LABEL: @tripleSubSub0
//       CHECK:   %[[cres:.+]] = arith.constant 25 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub0(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %c17, %arg0 : index
  %add2 = arith.subi %c42, %add1 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubSub0Ovf
//       CHECK:   %[[cres:.+]] = arith.constant 25 : index
//       CHECK:   %[[add:.+]] = arith.addi %arg0, %[[cres]] overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub0Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %c17, %arg0 overflow<nsw, nuw> : index
  %add2 = arith.subi %c42, %add1 overflow<nsw, nuw> : index
  return %add2 : index
}


// CHECK-LABEL: @tripleSubSub1
//       CHECK:   %[[cres:.+]] = arith.constant -25 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub1(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %c17, %arg0 : index
  %add2 = arith.subi %add1, %c42 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubSub1Ovf
//       CHECK:   %[[cres:.+]] = arith.constant -25 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub1Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %c17, %arg0 overflow<nsw, nuw> : index
  %add2 = arith.subi %add1, %c42 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubSub2
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub2(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %arg0, %c17 : index
  %add2 = arith.subi %c42, %add1 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubSub2Ovf
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.subi %[[cres]], %arg0 overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub2Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %arg0, %c17 overflow<nsw, nuw> : index
  %add2 = arith.subi %c42, %add1 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubSub3
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.subi %arg0, %[[cres]] : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub3(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %arg0, %c17 : index
  %add2 = arith.subi %add1, %c42 : index
  return %add2 : index
}

// CHECK-LABEL: @tripleSubSub3Ovf
//       CHECK:   %[[cres:.+]] = arith.constant 59 : index
//       CHECK:   %[[add:.+]] = arith.subi %arg0, %[[cres]] overflow<nsw, nuw> : index
//       CHECK:   return %[[add]]
func.func @tripleSubSub3Ovf(%arg0: index) -> index {
  %c17 = arith.constant 17 : index
  %c42 = arith.constant 42 : index
  %add1 = arith.subi %arg0, %c17 overflow<nsw, nuw> : index
  %add2 = arith.subi %add1, %c42 overflow<nsw, nuw> : index
  return %add2 : index
}

// CHECK-LABEL: @subAdd1
//  CHECK-NEXT:   return %arg0
func.func @subAdd1(%arg0: index, %arg1 : index) -> index {
  %add = arith.addi %arg0, %arg1 : index
  %sub = arith.subi %add, %arg1 : index
  return %sub : index
}

// CHECK-LABEL: @subAdd2
//  CHECK-NEXT:   return %arg1
func.func @subAdd2(%arg0: index, %arg1 : index) -> index {
  %add = arith.addi %arg0, %arg1 : index
  %sub = arith.subi %add, %arg0 : index
  return %sub : index
}

// CHECK-LABEL: @doubleAddSub1
//  CHECK-NEXT:   return %arg0
func.func @doubleAddSub1(%arg0: index, %arg1 : index) -> index {
  %sub = arith.subi %arg0, %arg1 : index
  %add = arith.addi %sub, %arg1 : index
  return %add : index
}

// CHECK-LABEL: @doubleAddSub2
//  CHECK-NEXT:   return %arg0
func.func @doubleAddSub2(%arg0: index, %arg1 : index) -> index {
  %sub = arith.subi %arg0, %arg1 : index
  %add = arith.addi %arg1, %sub : index
  return %add : index
}

// Negative test case to ensure no further folding is performed when there's a type mismatch between the values and the result.
// CHECK-LABEL:   func.func @nested_muli() -> i32 {
// CHECK:           %[[VAL_0:.*]] = "test.constant"() <{value = 2147483647 : i64}> : () -> i32
// CHECK:           %[[VAL_1:.*]] = "test.constant"() <{value = -2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_2:.*]] = "test.constant"() <{value = 2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_3:.*]] = arith.muli %[[VAL_0]], %[[VAL_1]] : i32
// CHECK:           %[[VAL_4:.*]] = arith.muli %[[VAL_3]], %[[VAL_2]] : i32
// CHECK:           return %[[VAL_4]] : i32
// CHECK:         }
func.func @nested_muli() -> (i32) {
  %0 = "test.constant"() {value = 0x7fffffff} : () -> i32
  %1 = "test.constant"() {value = -2147483648} : () -> i32
  %2 = "test.constant"() {value = 0x80000000} : () -> i32
  %4 = arith.muli %0, %1 : i32
  %5 = arith.muli %4, %2 : i32
  return %5 : i32
}

// CHECK-LABEL: @tripleMulIMulIIndex
//       CHECK:   %[[cres:.+]] = arith.constant 15 : index
//       CHECK:   %[[muli:.+]] = arith.muli %arg0, %[[cres]] : index
//       CHECK:   return %[[muli]]
func.func @tripleMulIMulIIndex(%arg0: index) -> index {
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %mul1 = arith.muli %arg0, %c3 : index
  %mul2 = arith.muli %mul1, %c5 : index
  return %mul2 : index
}

// CHECK-LABEL: @tripleMulIMulII32
//       CHECK:   %[[cres:.+]] = arith.constant -21 : i32
//       CHECK:   %[[muli:.+]] = arith.muli %arg0, %[[cres]] : i32
//       CHECK:   return %[[muli]]
func.func @tripleMulIMulII32(%arg0: i32) -> i32 {
  %c_n3 = arith.constant -3 : i32
  %c7 = arith.constant 7 : i32
  %mul1 = arith.muli %arg0, %c_n3 : i32
  %mul2 = arith.muli %mul1, %c7 : i32
  return %mul2 : i32
}

// CHECK-LABEL: @tripleMulLargeInt
//       CHECK:   %[[cres:.+]] = arith.constant 3618502788666131213697322783095070105623107215331596699973092056135872020482 : i256
//       CHECK:   %[[addi:.+]] = arith.addi %arg0, %[[cres]] : i256
//       CHECK:   return %[[addi]]
func.func @tripleMulLargeInt(%arg0: i256) -> i256 {
  %0 = arith.constant 3618502788666131213697322783095070105623107215331596699973092056135872020481 : i256
  %1 = arith.constant 1 : i256
  %2 = arith.addi %arg0, %0 : i256
  %3 = arith.addi %2, %1 : i256
  return %3 : i256
}

// At x = -100, the source computes 0, then 100, without signed overflow. The
// folded constant is -56, so retaining nsw would make x + (-56) poison.
// CHECK-LABEL: func.func @reassoc_add_add_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.addi %[[X]], %[[C]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_add_add_nsw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %a = arith.addi %x, %c100 overflow<nsw> : i8
  %r = arith.addi %a, %c100 overflow<nsw> : i8
  return %r : i8
}

// At x = 100, the source returns 1. The folded constant is unsigned 157,
// so retaining nuw would make the new addition poison.
// CHECK-LABEL: func.func @reassoc_add_sub_rhs_nuw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -99 : i8
// CHECK-NEXT: %[[R:.*]] = arith.addi %[[X]], %[[C]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_add_sub_rhs_nuw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %c1 = arith.constant 1 : i8
  %a = arith.subi %x, %c100 overflow<nuw> : i8
  %r = arith.addi %a, %c1 overflow<nuw> : i8
  return %r : i8
}

// At x = 50, the source returns -6 and satisfies both flags. The folded
// constant is 44, so retaining nuw would make 44 - x poison. Signed constant
// addition does not overflow, so nsw is retained independently.
// CHECK-LABEL: func.func @reassoc_add_sub_lhs_flags
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 44 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] overflow<nsw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_add_sub_lhs_flags(%x: i8) -> i8 {
  %cm56 = arith.constant -56 : i8
  %c100 = arith.constant 100 : i8
  %a = arith.subi %cm56, %x overflow<nsw, nuw> : i8
  %r = arith.addi %a, %c100 overflow<nsw, nuw> : i8
  return %r : i8
}

// At x = -1, the source returns -128. The folded constant is -128, so
// retaining nsw would make the new multiplication poison.
// CHECK-LABEL: func.func @reassoc_mul_mul_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -128 : i8
// CHECK-NEXT: %[[R:.*]] = arith.muli %[[X]], %[[C]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_mul_mul_nsw(%x: i8) -> i8 {
  %c2 = arith.constant 2 : i8
  %c64 = arith.constant 64 : i8
  %a = arith.muli %x, %c2 overflow<nsw> : i8
  %r = arith.muli %a, %c64 overflow<nsw> : i8
  return %r : i8
}

// At x = 100, the source returns 100. The folded constant is -56, so
// retaining nsw would make -56 - x poison.
// CHECK-LABEL: func.func @reassoc_sub_add_lhs_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_add_lhs_nsw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %cm100 = arith.constant -100 : i8
  %a = arith.addi %x, %cm100 overflow<nsw> : i8
  %r = arith.subi %c100, %a overflow<nsw> : i8
  return %r : i8
}

// At x = 100, the source returns -100. The folded constant is -56, so
// retaining nsw would make x - (-56) poison.
// CHECK-LABEL: func.func @reassoc_sub_sub_rhs_rhs_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[X]], %[[C]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_sub_rhs_rhs_nsw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %a = arith.subi %x, %c100 overflow<nsw> : i8
  %r = arith.subi %a, %c100 overflow<nsw> : i8
  return %r : i8
}

// At x = 100, the source returns 100. The folded constant is -56, so
// retaining nsw would make -56 - x poison.
// CHECK-LABEL: func.func @reassoc_sub_sub_rhs_lhs_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_sub_rhs_lhs_nsw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %cm100 = arith.constant -100 : i8
  %a = arith.subi %c100, %x overflow<nsw> : i8
  %r = arith.subi %a, %cm100 overflow<nsw> : i8
  return %r : i8
}

// At x = 100, the source returns 100. The folded constant is -56, so
// retaining nsw would make -56 - x poison.
// CHECK-LABEL: func.func @reassoc_sub_sub_lhs_rhs_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_sub_lhs_rhs_nsw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %a = arith.subi %x, %c100 overflow<nsw> : i8
  %r = arith.subi %c100, %a overflow<nsw> : i8
  return %r : i8
}

// At x = 100, the source returns 1. The folded constant is unsigned 157,
// so retaining nuw would make the new addition poison.
// CHECK-LABEL: func.func @reassoc_sub_sub_lhs_lhs_nuw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -99 : i8
// CHECK-NEXT: %[[R:.*]] = arith.addi %[[X]], %[[C]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_sub_lhs_lhs_nuw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %c1 = arith.constant 1 : i8
  %a = arith.subi %c100, %x overflow<nuw> : i8
  %r = arith.subi %c1, %a overflow<nuw> : i8
  return %r : i8
}

// Both common flags survive when the constant sum fits in both interpretations.
// CHECK-LABEL: func.func @reassoc_add_constants_keep_both
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 59 : i8
// CHECK-NEXT: %[[R:.*]] = arith.addi %[[X]], %[[C]] overflow<nsw, nuw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_add_constants_keep_both(%x: i8) -> i8 {
  %c17 = arith.constant 17 : i8
  %c42 = arith.constant 42 : i8
  %a = arith.addi %x, %c17 overflow<nsw, nuw> : i8
  %r = arith.addi %a, %c42 overflow<nsw, nuw> : i8
  return %r : i8
}

// 100 + 100 overflows signed arithmetic but fits unsigned arithmetic. At
// x = 100, the source returns 100 with both flags satisfied; the replacement
// must drop nsw while preserving nuw.
// CHECK-LABEL: func.func @reassoc_add_constants_keep_nuw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] overflow<nuw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_add_constants_keep_nuw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %a = arith.subi %c100, %x overflow<nsw, nuw> : i8
  %r = arith.addi %a, %c100 overflow<nsw, nuw> : i8
  return %r : i8
}

// -100 + -100 overflows in both interpretations. At x = -100, the source
// returns -100 with both flags satisfied, but the replacement's 56 - x
// overflows in both interpretations. Both flags must be dropped.
// CHECK-LABEL: func.func @reassoc_add_constants_drop_both
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_add_constants_drop_both(%x: i8) -> i8 {
  %cm100 = arith.constant -100 : i8
  %a = arith.subi %cm100, %x overflow<nsw, nuw> : i8
  %r = arith.addi %a, %cm100 overflow<nsw, nuw> : i8
  return %r : i8
}

// The constant subtraction is c1 - c0, not c0 - c1. 1 - 100 fits signed
// arithmetic but underflows unsigned arithmetic. At x = 100, the source and
// the replacement with nsw return 1; retaining nuw would introduce poison.
// CHECK-LABEL: func.func @reassoc_sub_constants_keep_nsw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -99 : i8
// CHECK-NEXT: %[[R:.*]] = arith.addi %[[X]], %[[C]] overflow<nsw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_constants_keep_nsw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %c1 = arith.constant 1 : i8
  %a = arith.subi %x, %c100 overflow<nsw, nuw> : i8
  %r = arith.addi %a, %c1 overflow<nsw, nuw> : i8
  return %r : i8
}

// -100 - 100 overflows signed arithmetic, while unsigned 156 - 100 fits.
// At x = 100, the source returns -100 with both flags satisfied; the new
// addition must drop nsw while preserving nuw.
// CHECK-LABEL: func.func @reassoc_sub_constants_keep_nuw
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 56 : i8
// CHECK-NEXT: %[[R:.*]] = arith.addi %[[X]], %[[C]] overflow<nuw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_constants_keep_nuw(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %cm100 = arith.constant -100 : i8
  %a = arith.subi %x, %c100 overflow<nsw, nuw> : i8
  %r = arith.addi %a, %cm100 overflow<nsw, nuw> : i8
  return %r : i8
}

// This pattern combines c0 - c1, the opposite order from the previous two
// patterns. 100 - 40 fits in both interpretations, so both flags survive.
// CHECK-LABEL: func.func @reassoc_sub_constants_forward_order
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 60 : i8
// CHECK-NEXT: %[[R:.*]] = arith.subi %[[C]], %[[X]] overflow<nsw, nuw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_sub_constants_forward_order(%x: i8) -> i8 {
  %c100 = arith.constant 100 : i8
  %c40 = arith.constant 40 : i8
  %a = arith.subi %c100, %x overflow<nsw, nuw> : i8
  %r = arith.subi %a, %c40 overflow<nsw, nuw> : i8
  return %r : i8
}

// A product that fits in both interpretations preserves both common flags.
// CHECK-LABEL: func.func @reassoc_mul_constants_keep_both
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 21 : i8
// CHECK-NEXT: %[[R:.*]] = arith.muli %[[X]], %[[C]] overflow<nsw, nuw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_mul_constants_keep_both(%x: i8) -> i8 {
  %c3 = arith.constant 3 : i8
  %c7 = arith.constant 7 : i8
  %a = arith.muli %x, %c3 overflow<nsw, nuw> : i8
  %r = arith.muli %a, %c7 overflow<nsw, nuw> : i8
  return %r : i8
}

// The negative signed boundary is representable: -64 * 2 is -128, unlike
// the overflowing positive 2 * 64 in the original multiplication regression.
// The unsigned constant product 192 * 2 overflows, so only nuw is removed.
// CHECK-LABEL: func.func @reassoc_mul_constants_signed_min
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant -128 : i8
// CHECK-NEXT: %[[R:.*]] = arith.muli %[[X]], %[[C]] overflow<nsw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_mul_constants_signed_min(%x: i8) -> i8 {
  %cm64 = arith.constant -64 : i8
  %c2 = arith.constant 2 : i8
  %a = arith.muli %x, %cm64 overflow<nsw, nuw> : i8
  %r = arith.muli %a, %c2 overflow<nsw, nuw> : i8
  return %r : i8
}

// Fitting constants only justify flags shared by both source operations.
// Preserve nsw without incorrectly copying the first multiplication's nuw.
// CHECK-LABEL: func.func @reassoc_mul_constants_intersect_flags
// CHECK-SAME: (%[[X:.*]]: i8)
// CHECK-NEXT: %[[C:.*]] = arith.constant 6 : i8
// CHECK-NEXT: %[[R:.*]] = arith.muli %[[X]], %[[C]] overflow<nsw> : i8
// CHECK-NEXT: return %[[R]] : i8
func.func @reassoc_mul_constants_intersect_flags(%x: i8) -> i8 {
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  %a = arith.muli %x, %c2 overflow<nsw, nuw> : i8
  %r = arith.muli %a, %c3 overflow<nsw> : i8
  return %r : i8
}

// CHECK-LABEL: @addiMuliToSubiRhsI32
//  CHECK-SAME:   (%[[ARG0:.+]]: i32, %[[ARG1:.+]]: i32)
//       CHECK:   %[[SUB:.+]] = arith.subi %[[ARG0]], %[[ARG1]] : i32
//       CHECK:   return %[[SUB]]
func.func @addiMuliToSubiRhsI32(%arg0: i32, %arg1: i32) -> i32 {
  %c-1 = arith.constant -1 : i32
  %neg = arith.muli %arg1, %c-1 : i32
  %add = arith.addi %arg0, %neg : i32
  return %add : i32
}

// CHECK-LABEL: @addiMuliToSubiRhsIndex
//  CHECK-SAME:   (%[[ARG0:.+]]: index, %[[ARG1:.+]]: index)
//       CHECK:   %[[SUB:.+]] = arith.subi %[[ARG0]], %[[ARG1]] : index
//       CHECK:   return %[[SUB]]
func.func @addiMuliToSubiRhsIndex(%arg0: index, %arg1: index) -> index {
  %c-1 = arith.constant -1 : index
  %neg = arith.muli %arg1, %c-1 : index
  %add = arith.addi %arg0, %neg : index
  return %add : index
}

// CHECK-LABEL: @addiMuliToSubiRhsVector
//  CHECK-SAME:   (%[[ARG0:.+]]: vector<3xi64>, %[[ARG1:.+]]: vector<3xi64>)
//       CHECK:   %[[SUB:.+]] = arith.subi %[[ARG0]], %[[ARG1]] : vector<3xi64>
//       CHECK:   return %[[SUB]]
func.func @addiMuliToSubiRhsVector(%arg0: vector<3xi64>, %arg1: vector<3xi64>) -> vector<3xi64> {
  %c-1 = arith.constant dense<-1> : vector<3xi64>
  %neg = arith.muli %arg1, %c-1 : vector<3xi64>
  %add = arith.addi %arg0, %neg : vector<3xi64>
  return %add : vector<3xi64>
}

// CHECK-LABEL: @addiMuliToSubiLhsI32
//  CHECK-SAME:   (%[[ARG0:.+]]: i32, %[[ARG1:.+]]: i32)
//       CHECK:   %[[SUB:.+]] = arith.subi %[[ARG0]], %[[ARG1]] : i32
//       CHECK:   return %[[SUB]]
func.func @addiMuliToSubiLhsI32(%arg0: i32, %arg1: i32) -> i32 {
  %c-1 = arith.constant -1 : i32
  %neg = arith.muli %arg1, %c-1 : i32
  %add = arith.addi %neg, %arg0 : i32
  return %add : i32
}

// CHECK-LABEL: @addiMuliToSubiLhsIndex
//  CHECK-SAME:   (%[[ARG0:.+]]: index, %[[ARG1:.+]]: index)
//       CHECK:   %[[SUB:.+]] = arith.subi %[[ARG0]], %[[ARG1]] : index
//       CHECK:   return %[[SUB]]
func.func @addiMuliToSubiLhsIndex(%arg0: index, %arg1: index) -> index {
  %c-1 = arith.constant -1 : index
  %neg = arith.muli %arg1, %c-1 : index
  %add = arith.addi %neg, %arg0 : index
  return %add : index
}

// CHECK-LABEL: @addiMuliToSubiLhsVector
//  CHECK-SAME:   (%[[ARG0:.+]]: vector<3xi64>, %[[ARG1:.+]]: vector<3xi64>)
//       CHECK:   %[[SUB:.+]] = arith.subi %[[ARG0]], %[[ARG1]] : vector<3xi64>
//       CHECK:   return %[[SUB]]
func.func @addiMuliToSubiLhsVector(%arg0: vector<3xi64>, %arg1: vector<3xi64>) -> vector<3xi64> {
  %c-1 = arith.constant dense<-1> : vector<3xi64>
  %neg = arith.muli %arg1, %c-1 : vector<3xi64>
  %add = arith.addi %neg, %arg0 : vector<3xi64>
  return %add : vector<3xi64>
}

// CHECK-LABEL: @adduiExtendedZeroRhs
//  CHECK-NEXT:   %[[false:.+]] = arith.constant false
//  CHECK-NEXT:   return %arg0, %[[false]]
func.func @adduiExtendedZeroRhs(%arg0: i32) -> (i32, i1) {
  %zero = arith.constant 0 : i32
  %sum, %overflow = arith.addui_extended %arg0, %zero: i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @adduiExtendedZeroRhsSplat
//  CHECK-NEXT:   %[[false:.+]] = arith.constant dense<false> : vector<4xi1>
//  CHECK-NEXT:   return %arg0, %[[false]]
func.func @adduiExtendedZeroRhsSplat(%arg0: vector<4xi32>) -> (vector<4xi32>, vector<4xi1>) {
  %zero = arith.constant dense<0> : vector<4xi32>
  %sum, %overflow = arith.addui_extended %arg0, %zero: vector<4xi32>, vector<4xi1>
  return %sum, %overflow : vector<4xi32>, vector<4xi1>
}

// CHECK-LABEL: @adduiExtendedZeroLhs
//  CHECK-NEXT:   %[[false:.+]] = arith.constant false
//  CHECK-NEXT:   return %arg0, %[[false]]
func.func @adduiExtendedZeroLhs(%arg0: i32) -> (i32, i1) {
  %zero = arith.constant 0 : i32
  %sum, %overflow = arith.addui_extended %zero, %arg0: i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @adduiExtendedUnusedOverflowScalar
//  CHECK-SAME:   (%[[LHS:.+]]: i32, %[[RHS:.+]]: i32) -> i32
//  CHECK-NEXT:   %[[RES:.+]] = arith.addi %[[LHS]], %[[RHS]] : i32
//  CHECK-NEXT:   return %[[RES]] : i32
func.func @adduiExtendedUnusedOverflowScalar(%arg0: i32, %arg1: i32) -> i32 {
  %sum, %overflow = arith.addui_extended %arg0, %arg1: i32, i1
  return %sum : i32
}

// CHECK-LABEL: @adduiExtendedUnusedOverflowVector
//  CHECK-SAME:   (%[[LHS:.+]]: vector<3xi32>, %[[RHS:.+]]: vector<3xi32>) -> vector<3xi32>
//  CHECK-NEXT:   %[[RES:.+]] = arith.addi %[[LHS]], %[[RHS]] : vector<3xi32>
//  CHECK-NEXT:   return %[[RES]] : vector<3xi32>
func.func @adduiExtendedUnusedOverflowVector(%arg0: vector<3xi32>, %arg1: vector<3xi32>) -> vector<3xi32> {
  %sum, %overflow = arith.addui_extended %arg0, %arg1: vector<3xi32>, vector<3xi1>
  return %sum : vector<3xi32>
}

// CHECK-LABEL: @adduiExtendedConstants
//  CHECK-DAG:    %[[false:.+]] = arith.constant false
//  CHECK-DAG:    %[[c50:.+]] = arith.constant 50 : i32
//  CHECK-NEXT:   return %[[c50]], %[[false]]
func.func @adduiExtendedConstants() -> (i32, i1) {
  %c13 = arith.constant 13 : i32
  %c37 = arith.constant 37 : i32
  %sum, %overflow = arith.addui_extended %c13, %c37: i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @adduiExtendedConstantsOverflow1
//  CHECK-DAG:    %[[true:.+]] = arith.constant true
//  CHECK-DAG:    %[[c0:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[c0]], %[[true]]
func.func @adduiExtendedConstantsOverflow1() -> (i32, i1) {
  %max = arith.constant 4294967295 : i32
  %c1 = arith.constant 1 : i32
  %sum, %overflow = arith.addui_extended %max, %c1: i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @adduiExtendedConstantsOverflow2
//  CHECK-DAG:    %[[true:.+]] = arith.constant true
//  CHECK-DAG:    %[[c_2:.+]] = arith.constant -2 : i32
// CHECK-NEXT:    return %[[c_2]], %[[true]]
func.func @adduiExtendedConstantsOverflow2() -> (i32, i1) {
  %max = arith.constant 4294967295 : i32
  %sum, %overflow = arith.addui_extended %max, %max: i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @adduiExtendedConstantsOverflowVector
//  CHECK-DAG:    %[[sum:.+]] = arith.constant dense<[1, 6, 2, 14]> : vector<4xi32>
//  CHECK-DAG:    %[[overflow:.+]] = arith.constant dense<[false, false, true, false]> : vector<4xi1>
// CHECK-NEXT:    return %[[sum]], %[[overflow]]
func.func @adduiExtendedConstantsOverflowVector() -> (vector<4xi32>, vector<4xi1>) {
  %v1 = arith.constant dense<[1, 3, 3, 7]> : vector<4xi32>
  %v2 = arith.constant dense<[0, 3, 4294967295, 7]> : vector<4xi32>
  %sum, %overflow = arith.addui_extended %v1, %v2 : vector<4xi32>, vector<4xi1>
  return %sum, %overflow : vector<4xi32>, vector<4xi1>
}

// CHECK-LABEL: @adduiExtendedConstantsSplatVector
//   CHECK-DAG:   %[[sum:.+]] = arith.constant dense<3> : vector<4xi32>
//   CHECK-DAG:   %[[overflow:.+]] = arith.constant dense<false> : vector<4xi1>
//  CHECK-NEXT:   return %[[sum]], %[[overflow]]
func.func @adduiExtendedConstantsSplatVector() -> (vector<4xi32>, vector<4xi1>) {
  %v1 = arith.constant dense<1> : vector<4xi32>
  %v2 = arith.constant dense<2> : vector<4xi32>
  %sum, %overflow = arith.addui_extended %v1, %v2 : vector<4xi32>, vector<4xi1>
  return %sum, %overflow : vector<4xi32>, vector<4xi1>
}

// CHECK-LABEL: @adduiExtendedPoisonLhs
//  CHECK-NEXT:   %[[P0:.+]] = ub.poison : i32
//  CHECK-NEXT:   %[[P1:.+]] = ub.poison : i1
//  CHECK-NEXT:   return %[[P0]], %[[P1]]
func.func @adduiExtendedPoisonLhs() -> (i32, i1) {
  %poison = ub.poison : i32
  %c5 = arith.constant 5 : i32
  %sum, %overflow = arith.addui_extended %poison, %c5 : i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @adduiExtendedPoisonRhs
//  CHECK-NEXT:   %[[P0:.+]] = ub.poison : i32
//  CHECK-NEXT:   %[[P1:.+]] = ub.poison : i1
//  CHECK-NEXT:   return %[[P0]], %[[P1]]
func.func @adduiExtendedPoisonRhs() -> (i32, i1) {
  %c5 = arith.constant 5 : i32
  %poison = ub.poison : i32
  %sum, %overflow = arith.addui_extended %c5, %poison : i32, i1
  return %sum, %overflow : i32, i1
}

// CHECK-LABEL: @subuiExtendedZeroRhs
//  CHECK-NEXT:   %[[false:.+]] = arith.constant false
//  CHECK-NEXT:   return %arg0, %[[false]]
func.func @subuiExtendedZeroRhs(%arg0: i32) -> (i32, i1) {
  %zero = arith.constant 0 : i32
  %diff, %borrow = arith.subui_extended %arg0, %zero: i32, i1
  return %diff, %borrow : i32, i1
}

// CHECK-LABEL: @subuiExtendedZeroRhsSplat
//  CHECK-NEXT:   %[[false:.+]] = arith.constant dense<false> : vector<4xi1>
//  CHECK-NEXT:   return %arg0, %[[false]]
func.func @subuiExtendedZeroRhsSplat(%arg0: vector<4xi32>) -> (vector<4xi32>, vector<4xi1>) {
  %zero = arith.constant dense<0> : vector<4xi32>
  %diff, %borrow = arith.subui_extended %arg0, %zero: vector<4xi32>, vector<4xi1>
  return %diff, %borrow : vector<4xi32>, vector<4xi1>
}

// CHECK-LABEL: @subuiExtendedSameOperand
//  CHECK-DAG:    %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-DAG:    %[[false:.+]] = arith.constant false
//  CHECK-NEXT:   return %[[zero]], %[[false]]
func.func @subuiExtendedSameOperand(%arg0: i32) -> (i32, i1) {
  %diff, %borrow = arith.subui_extended %arg0, %arg0: i32, i1
  return %diff, %borrow : i32, i1
}

// CHECK-LABEL: @subuiExtendedSameOperandVector
//  CHECK-DAG:    %[[zero:.+]] = arith.constant dense<0> : vector<4xi32>
//  CHECK-DAG:    %[[false:.+]] = arith.constant dense<false> : vector<4xi1>
//  CHECK-NEXT:   return %[[zero]], %[[false]]
func.func @subuiExtendedSameOperandVector(%arg0: vector<4xi32>) -> (vector<4xi32>, vector<4xi1>) {
  %diff, %borrow = arith.subui_extended %arg0, %arg0: vector<4xi32>, vector<4xi1>
  return %diff, %borrow : vector<4xi32>, vector<4xi1>
}

// CHECK-LABEL: @subuiExtendedUnusedBorrowScalar
//  CHECK-SAME:   (%[[LHS:.+]]: i32, %[[RHS:.+]]: i32) -> i32
//  CHECK-NEXT:   %[[RES:.+]] = arith.subi %[[LHS]], %[[RHS]] : i32
//  CHECK-NEXT:   return %[[RES]] : i32
func.func @subuiExtendedUnusedBorrowScalar(%arg0: i32, %arg1: i32) -> i32 {
  %diff, %borrow = arith.subui_extended %arg0, %arg1: i32, i1
  return %diff : i32
}

// CHECK-LABEL: @subuiExtendedUnusedBorrowVector
//  CHECK-SAME:   (%[[LHS:.+]]: vector<3xi32>, %[[RHS:.+]]: vector<3xi32>) -> vector<3xi32>
//  CHECK-NEXT:   %[[RES:.+]] = arith.subi %[[LHS]], %[[RHS]] : vector<3xi32>
//  CHECK-NEXT:   return %[[RES]] : vector<3xi32>
func.func @subuiExtendedUnusedBorrowVector(%arg0: vector<3xi32>, %arg1: vector<3xi32>) -> vector<3xi32> {
  %diff, %borrow = arith.subui_extended %arg0, %arg1: vector<3xi32>, vector<3xi1>
  return %diff : vector<3xi32>
}

// CHECK-LABEL: @subuiExtendedConstants
//  CHECK-DAG:    %[[false:.+]] = arith.constant false
//  CHECK-DAG:    %[[c2:.+]] = arith.constant 2 : i32
//  CHECK-NEXT:   return %[[c2]], %[[false]]
func.func @subuiExtendedConstants() -> (i32, i1) {
  %c5 = arith.constant 5 : i32
  %c3 = arith.constant 3 : i32
  %diff, %borrow = arith.subui_extended %c5, %c3: i32, i1
  return %diff, %borrow : i32, i1
}

// CHECK-LABEL: @subuiExtendedConstantsBorrow
//  CHECK-DAG:    %[[true:.+]] = arith.constant true
//  CHECK-DAG:    %[[c_2:.+]] = arith.constant -2 : i32
//  CHECK-NEXT:   return %[[c_2]], %[[true]]
func.func @subuiExtendedConstantsBorrow() -> (i32, i1) {
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %diff, %borrow = arith.subui_extended %c3, %c5: i32, i1
  return %diff, %borrow : i32, i1
}

// CHECK-LABEL: @subuiExtendedConstantsBorrowVector
//  CHECK-DAG:    %[[diff:.+]] = arith.constant dense<[1, 0, -1, 0]> : vector<4xi32>
//  CHECK-DAG:    %[[borrow:.+]] = arith.constant dense<[false, false, true, false]> : vector<4xi1>
//  CHECK-NEXT:   return %[[diff]], %[[borrow]]
func.func @subuiExtendedConstantsBorrowVector() -> (vector<4xi32>, vector<4xi1>) {
  %v1 = arith.constant dense<[1, 3, 3, 7]> : vector<4xi32>
  %v2 = arith.constant dense<[0, 3, 4, 7]> : vector<4xi32>
  %diff, %borrow = arith.subui_extended %v1, %v2 : vector<4xi32>, vector<4xi1>
  return %diff, %borrow : vector<4xi32>, vector<4xi1>
}

// CHECK-LABEL: @subuiExtendedPoisonLhs
//  CHECK-NEXT:   %[[P0:.+]] = ub.poison : i32
//  CHECK-NEXT:   %[[P1:.+]] = ub.poison : i1
//  CHECK-NEXT:   return %[[P0]], %[[P1]]
func.func @subuiExtendedPoisonLhs() -> (i32, i1) {
  %poison = ub.poison : i32
  %c5 = arith.constant 5 : i32
  %diff, %borrow = arith.subui_extended %poison, %c5 : i32, i1
  return %diff, %borrow : i32, i1
}

// CHECK-LABEL: @subuiExtendedPoisonRhs
//  CHECK-NEXT:   %[[P0:.+]] = ub.poison : i32
//  CHECK-NEXT:   %[[P1:.+]] = ub.poison : i1
//  CHECK-NEXT:   return %[[P0]], %[[P1]]
func.func @subuiExtendedPoisonRhs() -> (i32, i1) {
  %c5 = arith.constant 5 : i32
  %poison = ub.poison : i32
  %diff, %borrow = arith.subui_extended %c5, %poison : i32, i1
  return %diff, %borrow : i32, i1
}

// CHECK-LABEL: @mulsiExtendedZeroRhs
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[zero]], %[[zero]]
func.func @mulsiExtendedZeroRhs(%arg0: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %low, %high = arith.mulsi_extended %arg0, %zero: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @mulsiExtendedZeroRhsSplat
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant dense<0> : vector<3xi32>
//  CHECK-NEXT:   return %[[zero]], %[[zero]]
func.func @mulsiExtendedZeroRhsSplat(%arg0: vector<3xi32>) -> (vector<3xi32>, vector<3xi32>) {
  %zero = arith.constant dense<0> : vector<3xi32>
  %low, %high = arith.mulsi_extended %arg0, %zero: vector<3xi32>
  return %low, %high : vector<3xi32>, vector<3xi32>
}

// CHECK-LABEL: @mulsiExtendedZeroLhs
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[zero]], %[[zero]]
func.func @mulsiExtendedZeroLhs(%arg0: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %low, %high = arith.mulsi_extended %zero, %arg0: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @mulsiExtendedOneRhs
//  CHECK-SAME:   (%[[ARG:.+]]: i32) -> (i32, i32)
//  CHECK-NEXT:   %[[C0:.+]]  = arith.constant 0 : i32
//  CHECK-NEXT:   %[[CMP:.+]] = arith.cmpi slt, %[[ARG]], %[[C0]] : i32
//  CHECK-NEXT:   %[[EXT:.+]] = arith.extsi %[[CMP]] : i1 to i32
//  CHECK-NEXT:   return %[[ARG]], %[[EXT]] : i32, i32
func.func @mulsiExtendedOneRhs(%arg0: i32) -> (i32, i32) {
  %one = arith.constant 1 : i32
  %low, %high = arith.mulsi_extended %arg0, %one: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @mulsiExtendedOneRhsSplat
//  CHECK-SAME:   (%[[ARG:.+]]: vector<3xi32>) -> (vector<3xi32>, vector<3xi32>)
//  CHECK-NEXT:   %[[C0:.+]]  = arith.constant dense<0> : vector<3xi32>
//  CHECK-NEXT:   %[[CMP:.+]] = arith.cmpi slt, %[[ARG]], %[[C0]] : vector<3xi32>
//  CHECK-NEXT:   %[[EXT:.+]] = arith.extsi %[[CMP]] : vector<3xi1> to vector<3xi32>
//  CHECK-NEXT:   return %[[ARG]], %[[EXT]] : vector<3xi32>, vector<3xi32>
func.func @mulsiExtendedOneRhsSplat(%arg0: vector<3xi32>) -> (vector<3xi32>, vector<3xi32>) {
  %one = arith.constant dense<1> : vector<3xi32>
  %low, %high = arith.mulsi_extended %arg0, %one: vector<3xi32>
  return %low, %high : vector<3xi32>, vector<3xi32>
}

// CHECK-LABEL: @mulsiExtendedOneRhsI1
//  CHECK-SAME:   (%[[ARG:.+]]: i1) -> (i1, i1)
//  CHECK-NEXT:   %[[T:.+]]  = arith.constant true
//  CHECK-NEXT:   %[[LOW:.+]], %[[HIGH:.+]] = arith.mulsi_extended %[[ARG]], %[[T]] : i1
//  CHECK-NEXT:   return %[[LOW]], %[[HIGH]] : i1, i1
func.func @mulsiExtendedOneRhsI1(%arg0: i1) -> (i1, i1) {
  %one = arith.constant true
  %low, %high = arith.mulsi_extended %arg0, %one: i1
  return %low, %high : i1, i1
}

// CHECK-LABEL: @mulsiExtendedOneRhsSplatI1
//  CHECK-SAME:   (%[[ARG:.+]]: vector<3xi1>) -> (vector<3xi1>, vector<3xi1>)
//  CHECK-NEXT:   %[[TS:.+]]  = arith.constant dense<true> : vector<3xi1>
//  CHECK-NEXT:   %[[LOW:.+]], %[[HIGH:.+]] = arith.mulsi_extended %[[ARG]], %[[TS]] : vector<3xi1>
//  CHECK-NEXT:   return %[[LOW]], %[[HIGH]] : vector<3xi1>, vector<3xi1>
func.func @mulsiExtendedOneRhsSplatI1(%arg0: vector<3xi1>) -> (vector<3xi1>, vector<3xi1>) {
  %one = arith.constant dense<true> : vector<3xi1>
  %low, %high = arith.mulsi_extended %arg0, %one: vector<3xi1>
  return %low, %high : vector<3xi1>, vector<3xi1>
}

// CHECK-LABEL: @mulsiExtendedUnusedHigh
//  CHECK-SAME:   (%[[ARG:.+]]: i32) -> i32
//  CHECK-NEXT:   %[[RES:.+]] = arith.muli %[[ARG]], %[[ARG]] : i32
//  CHECK-NEXT:   return %[[RES]]
func.func @mulsiExtendedUnusedHigh(%arg0: i32) -> i32 {
  %low, %high = arith.mulsi_extended %arg0, %arg0: i32
  return %low : i32
}

// CHECK-LABEL: @mulsiExtendedScalarConstants
//  CHECK-DAG:    %[[c27:.+]] = arith.constant 27 : i8
//  CHECK-DAG:    %[[c_n3:.+]] = arith.constant -3 : i8
//  CHECK-NEXT:   return %[[c27]], %[[c_n3]]
func.func @mulsiExtendedScalarConstants() -> (i8, i8) {
  %c57 = arith.constant 57 : i8
  %c_n13 = arith.constant -13 : i8
  %low, %high = arith.mulsi_extended %c57, %c_n13: i8
  return %low, %high : i8, i8
}

// CHECK-LABEL: @mulsiExtendedVectorConstants
//  CHECK-DAG:    %[[cstLo:.+]] = arith.constant dense<[65, 79, 34]> : vector<3xi8>
//  CHECK-DAG:    %[[cstHi:.+]] = arith.constant dense<[0, 14, 0]> : vector<3xi8>
//  CHECK-NEXT:   return %[[cstLo]], %[[cstHi]]
func.func @mulsiExtendedVectorConstants() -> (vector<3xi8>, vector<3xi8>) {
  %cstA = arith.constant dense<[5, 37, -17]> : vector<3xi8>
  %cstB = arith.constant dense<[13, 99, -2]> : vector<3xi8>
  %low, %high = arith.mulsi_extended %cstA, %cstB: vector<3xi8>
  return %low, %high : vector<3xi8>, vector<3xi8>
}

// CHECK-LABEL: @muluiExtendedZeroRhs
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[zero]], %[[zero]]
func.func @muluiExtendedZeroRhs(%arg0: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %low, %high = arith.mului_extended %arg0, %zero: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @muluiExtendedZeroRhsSplat
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant dense<0> : vector<3xi32>
//  CHECK-NEXT:   return %[[zero]], %[[zero]]
func.func @muluiExtendedZeroRhsSplat(%arg0: vector<3xi32>) -> (vector<3xi32>, vector<3xi32>) {
  %zero = arith.constant dense<0> : vector<3xi32>
  %low, %high = arith.mului_extended %arg0, %zero: vector<3xi32>
  return %low, %high : vector<3xi32>, vector<3xi32>
}

// CHECK-LABEL: @muluiExtendedZeroLhs
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[zero]], %[[zero]]
func.func @muluiExtendedZeroLhs(%arg0: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %low, %high = arith.mului_extended %zero, %arg0: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @muluiExtendedOneRhs
//  CHECK-SAME:   (%[[ARG:.+]]: i32) -> (i32, i32)
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[ARG]], %[[zero]]
func.func @muluiExtendedOneRhs(%arg0: i32) -> (i32, i32) {
  %zero = arith.constant 1 : i32
  %low, %high = arith.mului_extended %arg0, %zero: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @muluiExtendedOneRhsSplat
//  CHECK-SAME:   (%[[ARG:.+]]: vector<3xi32>) -> (vector<3xi32>, vector<3xi32>)
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant dense<0> : vector<3xi32>
//  CHECK-NEXT:   return %[[ARG]], %[[zero]]
func.func @muluiExtendedOneRhsSplat(%arg0: vector<3xi32>) -> (vector<3xi32>, vector<3xi32>) {
  %zero = arith.constant dense<1> : vector<3xi32>
  %low, %high = arith.mului_extended %arg0, %zero: vector<3xi32>
  return %low, %high : vector<3xi32>, vector<3xi32>
}

// CHECK-LABEL: @muluiExtendedOneLhs
//  CHECK-SAME:   (%[[ARG:.+]]: i32) -> (i32, i32)
//  CHECK-NEXT:   %[[zero:.+]] = arith.constant 0 : i32
//  CHECK-NEXT:   return %[[ARG]], %[[zero]]
func.func @muluiExtendedOneLhs(%arg0: i32) -> (i32, i32) {
  %zero = arith.constant 1 : i32
  %low, %high = arith.mului_extended %zero, %arg0: i32
  return %low, %high : i32, i32
}

// CHECK-LABEL: @muluiExtendedUnusedHigh
//  CHECK-SAME:   (%[[ARG:.+]]: i32) -> i32
//  CHECK-NEXT:   %[[RES:.+]] = arith.muli %[[ARG]], %[[ARG]] : i32
//  CHECK-NEXT:   return %[[RES]]
func.func @muluiExtendedUnusedHigh(%arg0: i32) -> i32 {
  %low, %high = arith.mului_extended %arg0, %arg0: i32
  return %low : i32
}

// This shouldn't be folded.
// CHECK-LABEL: @muluiExtendedUnusedLow
//  CHECK-SAME:   (%[[ARG:.+]]: i32) -> i32
//  CHECK-NEXT:   %[[LOW:.+]], %[[HIGH:.+]] = arith.mului_extended %[[ARG]], %[[ARG]] : i32
//  CHECK-NEXT:   return %[[HIGH]]
func.func @muluiExtendedUnusedLow(%arg0: i32) -> i32 {
  %low, %high = arith.mului_extended %arg0, %arg0: i32
  return %high : i32
}

// CHECK-LABEL: @muluiExtendedScalarConstants
//  CHECK-DAG:    %[[c157:.+]] = arith.constant -99 : i8
//  CHECK-DAG:    %[[c29:.+]] = arith.constant 29 : i8
//  CHECK-NEXT:   return %[[c157]], %[[c29]]
func.func @muluiExtendedScalarConstants() -> (i8, i8) {
  %c57 = arith.constant 57 : i8
  %c133 = arith.constant 133 : i8
  %low, %high = arith.mului_extended %c57, %c133: i8 // = 7581
  return %low, %high : i8, i8
}

// CHECK-LABEL: @muluiExtendedVectorConstants
//  CHECK-DAG:    %[[cstLo:.+]] = arith.constant dense<[65, 79, 1]> : vector<3xi8>
//  CHECK-DAG:    %[[cstHi:.+]] = arith.constant dense<[0, 14, -2]> : vector<3xi8>
//  CHECK-NEXT:   return %[[cstLo]], %[[cstHi]]
func.func @muluiExtendedVectorConstants() -> (vector<3xi8>, vector<3xi8>) {
  %cstA = arith.constant dense<[5, 37, 255]> : vector<3xi8>
  %cstB = arith.constant dense<[13, 99, 255]> : vector<3xi8>
  %low, %high = arith.mului_extended %cstA, %cstB: vector<3xi8>
  return %low, %high : vector<3xi8>, vector<3xi8>
}

// CHECK-LABEL: @notCmpEQ
//       CHECK:   %[[cres:.+]] = arith.cmpi ne, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpEQ(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "eq", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpEQ2
//       CHECK:   %[[cres:.+]] = arith.cmpi ne, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpEQ2(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "eq", %arg0, %arg1 : i8
  %ncmp = arith.xori %true, %cmp : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpNE
//       CHECK:   %[[cres:.+]] = arith.cmpi eq, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpNE(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "ne", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpSLT
//       CHECK:   %[[cres:.+]] = arith.cmpi sge, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpSLT(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "slt", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpSLE
//       CHECK:   %[[cres:.+]] = arith.cmpi sgt, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpSLE(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "sle", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpSGT
//       CHECK:   %[[cres:.+]] = arith.cmpi sle, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpSGT(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "sgt", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpSGE
//       CHECK:   %[[cres:.+]] = arith.cmpi slt, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpSGE(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "sge", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpULT
//       CHECK:   %[[cres:.+]] = arith.cmpi uge, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpULT(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "ult", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpULE
//       CHECK:   %[[cres:.+]] = arith.cmpi ugt, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpULE(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "ule", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpUGT
//       CHECK:   %[[cres:.+]] = arith.cmpi ule, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpUGT(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "ugt", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpUGE
//       CHECK:   %[[cres:.+]] = arith.cmpi ult, %arg0, %arg1 : i8
//       CHECK:   return %[[cres]]
func.func @notCmpUGE(%arg0: i8, %arg1: i8) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpi "uge", %arg0, %arg1 : i8
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFOEQ
//       CHECK:   %[[cres:.+]] = arith.cmpf une, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFOEQ(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "oeq", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFOGT
//       CHECK:   %[[cres:.+]] = arith.cmpf ule, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFOGT(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ogt", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFOGE
//       CHECK:   %[[cres:.+]] = arith.cmpf ult, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFOGE(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "oge", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFOLT
//       CHECK:   %[[cres:.+]] = arith.cmpf uge, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFOLT(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "olt", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFOLE
//       CHECK:   %[[cres:.+]] = arith.cmpf ugt, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFOLE(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ole", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFONE
//       CHECK:   %[[cres:.+]] = arith.cmpf ueq, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFONE(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "one", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFORD
//       CHECK:   %[[cres:.+]] = arith.cmpf uno, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFORD(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ord", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFUEQ
//       CHECK:   %[[cres:.+]] = arith.cmpf one, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFUEQ(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ueq", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFUGT
//       CHECK:   %[[cres:.+]] = arith.cmpf ole, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFUGT(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ugt", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFUGE
//       CHECK:   %[[cres:.+]] = arith.cmpf olt, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFUGE(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "uge", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFULT
//       CHECK:   %[[cres:.+]] = arith.cmpf oge, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFULT(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ult", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFULE
//       CHECK:   %[[cres:.+]] = arith.cmpf ogt, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFULE(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "ule", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFUNE
//       CHECK:   %[[cres:.+]] = arith.cmpf oeq, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFUNE(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "une", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpFUNO
//       CHECK:   %[[cres:.+]] = arith.cmpf ord, %arg0, %arg1 : f32
//       CHECK:   return %[[cres]]
func.func @notCmpFUNO(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf "uno", %arg0, %arg1 : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// CHECK-LABEL: @notCmpF_fastmath
//       CHECK:   %[[cres:.+]] = arith.cmpf ugt, %arg0, %arg1 fastmath<nnan,ninf> : f32
//       CHECK:   return %[[cres]]
func.func @notCmpF_fastmath(%arg0: f32, %arg1: f32) -> i1 {
  %true = arith.constant true
  %cmp = arith.cmpf ole, %arg0, %arg1 fastmath<nnan,ninf> : f32
  %ncmp = arith.xori %cmp, %true : i1
  return %ncmp : i1
}

// -----

// CHECK-LABEL: @xorxor(
//       CHECK-NOT: xori
//       CHECK:   return %arg0
func.func @xorxor(%cmp : i1) -> i1 {
  %true = arith.constant true
  %ncmp = arith.xori %cmp, %true : i1
  %nncmp = arith.xori %ncmp, %true : i1
  return %nncmp : i1
}

// CHECK-LABEL: @xorOfExtSI
//       CHECK:  %[[comb:.+]] = arith.xori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extsi %[[comb]] : i8 to i64
//       CHECK:   return %[[ext]]
func.func @xorOfExtSI(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extsi %arg0 : i8 to i64
  %ext1 = arith.extsi %arg1 : i8 to i64
  %res = arith.xori %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @xorOfExtUI
//       CHECK:  %[[comb:.+]] = arith.xori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] : i8 to i64
//       CHECK:   return %[[ext]]
func.func @xorOfExtUI(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.xori %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @xorOfExtUI_nneg_both
//       CHECK:  %[[comb:.+]] = arith.xori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] nneg : i8 to i64
//       CHECK:   return %[[ext]]
func.func @xorOfExtUI_nneg_both(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 nneg : i8 to i64
  %ext1 = arith.extui %arg1 nneg : i8 to i64
  %res = arith.xori %ext0, %ext1 : i64
  return %res : i64
}

// CHECK-LABEL: @xorOfExtUI_nneg_mixed
//       CHECK:  %[[comb:.+]] = arith.xori %arg0, %arg1 : i8
//       CHECK:  %[[ext:.+]] = arith.extui %[[comb]] : i8 to i64
//   CHECK-NOT:  nneg
//       CHECK:   return %[[ext]]
func.func @xorOfExtUI_nneg_mixed(%arg0: i8, %arg1: i8) -> i64 {
  %ext0 = arith.extui %arg0 nneg : i8 to i64
  %ext1 = arith.extui %arg1 : i8 to i64
  %res = arith.xori %ext0, %ext1 : i64
  return %res : i64
}

// -----

// CHECK-LABEL: @xorOfXorConstant
//       CHECK:   %[[cres:.+]] = arith.constant 6 : i32
//       CHECK:   %[[xor:.+]] = arith.xori %arg0, %[[cres]] : i32
//       CHECK:   return %[[xor]]
func.func @xorOfXorConstant(%arg0: i32) -> i32 {
  %c12 = arith.constant 12 : i32
  %c10 = arith.constant 10 : i32
  %x1 = arith.xori %arg0, %c12 : i32
  %x2 = arith.xori %x1, %c10 : i32
  return %x2 : i32
}

// -----

// CHECK-LABEL: @xorOfXorConstantIndex
//       CHECK:   %[[cres:.+]] = arith.constant 6 : index
//       CHECK:   %[[xor:.+]] = arith.xori %arg0, %[[cres]] : index
//       CHECK:   return %[[xor]]
func.func @xorOfXorConstantIndex(%arg0: index) -> index {
  %c12 = arith.constant 12 : index
  %c10 = arith.constant 10 : index
  %x1 = arith.xori %arg0, %c12 : index
  %x2 = arith.xori %x1, %c10 : index
  return %x2 : index
}

// -----

// CHECK-LABEL: @xorOfXorConstantMultiUse
//       CHECK:   %[[C6:.+]] = arith.constant 6 : i32
//       CHECK:   %[[C12:.+]] = arith.constant 12 : i32
//       CHECK:   %[[X1:.+]] = arith.xori %arg0, %[[C12]] : i32
//       CHECK:   %[[X2:.+]] = arith.xori %arg0, %[[C6]] : i32
//       CHECK:   return %[[X1]], %[[X2]]
func.func @xorOfXorConstantMultiUse(%arg0: i32) -> (i32, i32) {
  %c12 = arith.constant 12 : i32
  %c10 = arith.constant 10 : i32
  %x1 = arith.xori %arg0, %c12 : i32
  %x2 = arith.xori %x1, %c10 : i32
  return %x1, %x2 : i32, i32
}

// -----

// Negative test case to ensure no further folding is performed when there's a type mismatch between the values and the result.
// CHECK-LABEL:   func.func @nested_xori() -> i32 {
// CHECK:           %[[VAL_0:.*]] = "test.constant"() <{value = 2147483647 : i64}> : () -> i32
// CHECK:           %[[VAL_1:.*]] = "test.constant"() <{value = -2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_2:.*]] = "test.constant"() <{value = 2147483648 : i64}> : () -> i32
// CHECK:           %[[VAL_3:.*]] = arith.xori %[[VAL_0]], %[[VAL_1]] : i32
// CHECK:           %[[VAL_4:.*]] = arith.xori %[[VAL_3]], %[[VAL_2]] : i32
// CHECK:           return %[[VAL_4]] : i32
// CHECK:         }
func.func @nested_xori() -> (i32) {
  %0 = "test.constant"() {value = 0x7fffffff} : () -> i32
  %1 = "test.constant"() {value = -2147483648} : () -> i32
  %2 = "test.constant"() {value = 0x80000000} : () -> i32
  %4 = arith.xori %0, %1 : i32
  %5 = arith.xori %4, %2 : i32
  return %5 : i32
}

// -----

// CHECK-LABEL: @bitcastSameType(
// CHECK-SAME: %[[ARG:[a-zA-Z0-9_]*]]
func.func @bitcastSameType(%arg : f32) -> f32 {
  // CHECK: return %[[ARG]]
  %res = arith.bitcast %arg : f32 to f32
  return %res : f32
}

// -----

// CHECK-LABEL: @bitcastConstantFPtoI(
func.func @bitcastConstantFPtoI() -> i32 {
  // CHECK: %[[C0:.+]] = arith.constant 0 : i32
  // CHECK: return %[[C0]]
  %c0 = arith.constant 0.0 : f32
  %res = arith.bitcast %c0 : f32 to i32
  return %res : i32
}

// -----

// CHECK-LABEL: @bitcastConstantItoFP(
func.func @bitcastConstantItoFP() -> f32 {
  // CHECK: %[[C0:.+]] = arith.constant 0.0{{.*}} : f32
  // CHECK: return %[[C0]]
  %c0 = arith.constant 0 : i32
  %res = arith.bitcast %c0 : i32 to f32
  return %res : f32
}

// -----

// CHECK-LABEL: @bitcastConstantFPtoFP(
func.func @bitcastConstantFPtoFP() -> f16 {
  // CHECK: %[[C0:.+]] = arith.constant 0.0{{.*}} : f16
  // CHECK: return %[[C0]]
  %c0 = arith.constant 0.0 : bf16
  %res = arith.bitcast %c0 : bf16 to f16
  return %res : f16
}

// -----

// CHECK-LABEL: @bitcastConstantVecFPtoI(
func.func @bitcastConstantVecFPtoI() -> vector<3xf32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<0.0{{.*}}> : vector<3xf32>
  // CHECK: return %[[C0]]
  %c0 = arith.constant dense<0> : vector<3xi32>
  %res = arith.bitcast %c0 : vector<3xi32> to vector<3xf32>
  return %res : vector<3xf32>
}

// -----

// CHECK-LABEL: @bitcastConstantVecItoFP(
func.func @bitcastConstantVecItoFP() -> vector<3xi32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<0> : vector<3xi32>
  // CHECK: return %[[C0]]
  %c0 = arith.constant dense<0.0> : vector<3xf32>
  %res = arith.bitcast %c0 : vector<3xf32> to vector<3xi32>
  return %res : vector<3xi32>
}

// -----

// CHECK-LABEL: @bitcastConstantVecFPtoFP(
func.func @bitcastConstantVecFPtoFP() -> vector<3xbf16> {
  // CHECK: %[[C0:.+]] = arith.constant dense<0.0{{.*}}> : vector<3xbf16>
  // CHECK: return %[[C0]]
  %c0 = arith.constant dense<0.0> : vector<3xf16>
  %res = arith.bitcast %c0 : vector<3xf16> to vector<3xbf16>
  return %res : vector<3xbf16>
}

// -----

// CHECK-LABEL: @bitcastBackAndForth(
// CHECK-SAME: %[[ARG:[a-zA-Z0-9_]*]]
func.func @bitcastBackAndForth(%arg : i32) -> i32 {
  // CHECK: return %[[ARG]]
  %f = arith.bitcast %arg : i32 to f32
  %res = arith.bitcast %f : f32 to i32
  return %res : i32
}

// -----

// CHECK-LABEL: @bitcastOfBitcast(
// CHECK-SAME: %[[ARG:[a-zA-Z0-9_]*]]
func.func @bitcastOfBitcast(%arg : i16) -> i16 {
  // CHECK: return %[[ARG]]
  %f = arith.bitcast %arg : i16 to f16
  %bf = arith.bitcast %f : f16 to bf16
  %res = arith.bitcast %bf : bf16 to i16
  return %res : i16
}

// -----

// CHECK-LABEL: @bitcastPoisonItoFP(
func.func @bitcastPoisonItoFP() -> f32 {
  // CHECK: %[[P:.+]] = ub.poison : f32
  // CHECK: return %[[P]] : f32
  %p = ub.poison : i32
  %res = arith.bitcast %p : i32 to f32
  return %res : f32
}

// -----

// CHECK-LABEL: @bitcastPoisonFPtoI(
func.func @bitcastPoisonFPtoI() -> i32 {
  // CHECK: %[[P:.+]] = ub.poison : i32
  // CHECK: return %[[P]] : i32
  %p = ub.poison : f32
  %res = arith.bitcast %p : f32 to i32
  return %res : i32
}

// -----

// CHECK-LABEL: func @bitcastChain(
//  CHECK-SAME:     %[[arg:.*]]: i16)
//       CHECK:   %[[cast:.*]] = arith.bitcast %[[arg]] : i16 to f16
//       CHECK:   return %[[cast]]
func.func @bitcastChain(%arg: i16) -> f16 {
  %0 = arith.bitcast %arg : i16 to bf16
  %1 = arith.bitcast %0 : bf16 to f16
  return %1 : f16
}

// -----

// CHECK-LABEL: func @bitcastForeignConstantAttr
func.func @bitcastForeignConstantAttr() -> f64 {
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : i64
  // CHECK: %[[CAST:.*]] = arith.bitcast %[[UNDEF]] : i64 to f64
  // CHECK: return %[[CAST]] : f64
  %0 = llvm.mlir.undef : i64
  %1 = arith.bitcast %0 : i64 to f64
  return %1 : f64
}

// -----

// CHECK-LABEL: test_maxsi
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MAX_INT_CST:.+]] = arith.constant 127
// CHECK: %[[X:.+]] = arith.maxsi %arg0, %[[C0]]
// CHECK: return %arg0, %[[MAX_INT_CST]], %arg0, %[[X]]
func.func @test_maxsi(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 127 : i8
  %minIntCst = arith.constant -128 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.maxsi %arg0, %arg0 : i8
  %1 = arith.maxsi %arg0, %maxIntCst : i8
  %2 = arith.maxsi %arg0, %minIntCst : i8
  %3 = arith.maxsi %arg0, %c0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// CHECK-LABEL: test_maxsi2
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MAX_INT_CST:.+]] = arith.constant 127
// CHECK: %[[X:.+]] = arith.maxsi %arg0, %[[C0]]
// CHECK: return %arg0, %[[MAX_INT_CST]], %arg0, %[[X]]
func.func @test_maxsi2(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 127 : i8
  %minIntCst = arith.constant -128 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.maxsi %arg0, %arg0 : i8
  %1 = arith.maxsi %maxIntCst, %arg0: i8
  %2 = arith.maxsi %minIntCst, %arg0: i8
  %3 = arith.maxsi %c0, %arg0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// -----

// CHECK-LABEL: test_maxui
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MAX_INT_CST:.+]] = arith.constant -1
// CHECK: %[[X:.+]] = arith.maxui %arg0, %[[C0]]
// CHECK: return %arg0, %[[MAX_INT_CST]], %arg0, %[[X]]
func.func @test_maxui(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 255 : i8
  %minIntCst = arith.constant 0 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.maxui %arg0, %arg0 : i8
  %1 = arith.maxui %arg0, %maxIntCst : i8
  %2 = arith.maxui %arg0, %minIntCst : i8
  %3 = arith.maxui %arg0, %c0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// CHECK-LABEL: test_maxui
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MAX_INT_CST:.+]] = arith.constant -1
// CHECK: %[[X:.+]] = arith.maxui %arg0, %[[C0]]
// CHECK: return %arg0, %[[MAX_INT_CST]], %arg0, %[[X]]
func.func @test_maxui2(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 255 : i8
  %minIntCst = arith.constant 0 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.maxui %arg0, %arg0 : i8
  %1 = arith.maxui %maxIntCst, %arg0 : i8
  %2 = arith.maxui %minIntCst, %arg0 : i8
  %3 = arith.maxui %c0, %arg0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// -----

// CHECK-LABEL: test_minsi
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MIN_INT_CST:.+]] = arith.constant -128
// CHECK: %[[X:.+]] = arith.minsi %arg0, %[[C0]]
// CHECK: return %arg0, %arg0, %[[MIN_INT_CST]], %[[X]]
func.func @test_minsi(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 127 : i8
  %minIntCst = arith.constant -128 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.minsi %arg0, %arg0 : i8
  %1 = arith.minsi %arg0, %maxIntCst : i8
  %2 = arith.minsi %arg0, %minIntCst : i8
  %3 = arith.minsi %arg0, %c0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// CHECK-LABEL: test_minsi
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MIN_INT_CST:.+]] = arith.constant -128
// CHECK: %[[X:.+]] = arith.minsi %arg0, %[[C0]]
// CHECK: return %arg0, %arg0, %[[MIN_INT_CST]], %[[X]]
func.func @test_minsi2(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 127 : i8
  %minIntCst = arith.constant -128 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.minsi %arg0, %arg0 : i8
  %1 = arith.minsi %maxIntCst, %arg0 : i8
  %2 = arith.minsi %minIntCst, %arg0 : i8
  %3 = arith.minsi %c0, %arg0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// -----

// CHECK-LABEL: test_minui
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MIN_INT_CST:.+]] = arith.constant 0
// CHECK: %[[X:.+]] = arith.minui %arg0, %[[C0]]
// CHECK: return %arg0, %arg0, %[[MIN_INT_CST]], %[[X]]
func.func @test_minui(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 255 : i8
  %minIntCst = arith.constant 0 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.minui %arg0, %arg0 : i8
  %1 = arith.minui %arg0, %maxIntCst : i8
  %2 = arith.minui %arg0, %minIntCst : i8
  %3 = arith.minui %arg0, %c0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// CHECK-LABEL: test_minui
// CHECK-DAG: %[[C0:.+]] = arith.constant 42
// CHECK-DAG: %[[MIN_INT_CST:.+]] = arith.constant 0
// CHECK: %[[X:.+]] = arith.minui %arg0, %[[C0]]
// CHECK: return %arg0, %arg0, %[[MIN_INT_CST]], %[[X]]
func.func @test_minui2(%arg0 : i8) -> (i8, i8, i8, i8) {
  %maxIntCst = arith.constant 255 : i8
  %minIntCst = arith.constant 0 : i8
  %c0 = arith.constant 42 : i8
  %0 = arith.minui %arg0, %arg0 : i8
  %1 = arith.minui %maxIntCst, %arg0 : i8
  %2 = arith.minui %minIntCst, %arg0 : i8
  %3 = arith.minui %c0, %arg0 : i8
  return %0, %1, %2, %3: i8, i8, i8, i8
}

// -----

// CHECK-LABEL: @test_minimumf(
func.func @test_minimumf(%arg0 : f32) -> (f32, f32, f32) {
  // CHECK-DAG:   %[[C0:.+]] = arith.constant 0.0
  // CHECK-NEXT:  %[[X:.+]] = arith.minimumf %arg0, %[[C0]]
  // CHECK-NEXT:  return %[[X]], %arg0, %arg0
  %c0 = arith.constant 0.0 : f32
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.minimumf %c0, %arg0 : f32
  %1 = arith.minimumf %arg0, %arg0 : f32
  %2 = arith.minimumf %inf, %arg0 : f32
  return %0, %1, %2 : f32, f32, f32
}

// -----

// CHECK-LABEL: @test_maximumf(
func.func @test_maximumf(%arg0 : f32) -> (f32, f32, f32) {
  // CHECK-DAG:   %[[C0:.+]] = arith.constant
  // CHECK-NEXT:  %[[X:.+]] = arith.maximumf %arg0, %[[C0]]
  // CHECK-NEXT:   return %[[X]], %arg0, %arg0
  %c0 = arith.constant 0.0 : f32
  %-inf = arith.constant 0xFF800000 : f32
  %0 = arith.maximumf %c0, %arg0 : f32
  %1 = arith.maximumf %arg0, %arg0 : f32
  %2 = arith.maximumf %-inf, %arg0 : f32
  return %0, %1, %2 : f32, f32, f32
}

// -----

// CHECK-LABEL: @test_minnumf(
func.func @test_minnumf(%arg0 : f32) -> (f32, f32, f32, f32) {
  // CHECK-DAG:   %[[C0:.+]] = arith.constant 0.0
  // CHECK-DAG:   %[[INF:.+]] = arith.constant
  // CHECK-NEXT:  %[[X:.+]] = arith.minnumf %arg0, %[[C0]]
  // CHECK-NEXT:  %[[Y:.+]] = arith.minnumf %arg0, %[[INF]]
  // CHECK-NEXT:   return %[[X]], %arg0, %[[Y]], %arg0
  %c0 = arith.constant 0.0 : f32
  %inf = arith.constant 0x7F800000 : f32
  %nan = arith.constant 0x7FC00000 : f32
  %0 = arith.minnumf %c0, %arg0 : f32
  %1 = arith.minnumf %arg0, %arg0 : f32
  %2 = arith.minnumf %inf, %arg0 : f32
  %3 = arith.minnumf %nan, %arg0 : f32
  return %0, %1, %2, %3 : f32, f32, f32, f32
}

// -----

// CHECK-LABEL: @test_maxnumf(
func.func @test_maxnumf(%arg0 : f32) -> (f32, f32, f32, f32) {
  // CHECK-DAG:   %[[C0:.+]] = arith.constant 0.0
  // CHECK-DAG:   %[[NINF:.+]] = arith.constant
  // CHECK-NEXT:  %[[X:.+]] = arith.maxnumf %arg0, %[[C0]]
  // CHECK-NEXT:  %[[Y:.+]] = arith.maxnumf %arg0, %[[NINF]]
  // CHECK-NEXT:   return %[[X]], %arg0, %[[Y]], %arg0
  %c0 = arith.constant 0.0 : f32
  %-inf = arith.constant 0xFF800000 : f32
  %nan = arith.constant 0x7FC00000 : f32
  %0 = arith.maxnumf %c0, %arg0 : f32
  %1 = arith.maxnumf %arg0, %arg0 : f32
  %2 = arith.maxnumf %-inf, %arg0 : f32
  %3 = arith.maxnumf %nan, %arg0 : f32
  return %0, %1, %2, %3 : f32, f32, f32, f32
}

// -----

// CHECK-LABEL: @test_addf(
func.func @test_addf(%arg0 : f32) -> (f32, f32, f32, f32, f32) {
  // CHECK-DAG:   %[[C2:.+]] = arith.constant 2.0
  // CHECK-DAG:   %[[C0:.+]] = arith.constant 0.0
  // CHECK-NEXT:  %[[X:.+]] = arith.addf %arg0, %[[C0]]
  // CHECK-NEXT:   return %[[X]], %arg0, %arg0, %[[C2]], %arg0
  %c0 = arith.constant 0.0 : f32
  %c-0 = arith.constant -0.0 : f32
  %c1 = arith.constant 1.0 : f32
  %0 = arith.addf %c0, %arg0 : f32
  %1 = arith.addf %arg0, %c-0 : f32
  %2 = arith.addf %c-0, %arg0 : f32
  %3 = arith.addf %c1, %c1 : f32
  %4 = arith.addf %c0, %arg0 fastmath<nsz> : f32
  return %0, %1, %2, %3, %4 : f32, f32, f32, f32, f32
}

// -----

// CHECK-LABEL: @test_subf(
func.func @test_subf(%arg0 : f16) -> (f16, f16, f16, f16) {
  // CHECK-DAG:   %[[C1:.+]] = arith.constant -1.0
  // CHECK-DAG:   %[[C0:.+]] = arith.constant -0.0
  // CHECK-NEXT:  %[[X:.+]] = arith.subf %arg0, %[[C0]]
  // CHECK-NEXT:   return %arg0, %[[X]], %[[C1]], %arg0
  %c0 = arith.constant 0.0 : f16
  %c-0 = arith.constant -0.0 : f16
  %c1 = arith.constant 1.0 : f16
  %0 = arith.subf %arg0, %c0 : f16
  %1 = arith.subf %arg0, %c-0 : f16
  %2 = arith.subf %c0, %c1 : f16
  %3 = arith.subf %arg0, %c-0 fastmath<nsz> : f16
  return %0, %1, %2, %3 : f16, f16, f16, f16
}

// CHECK-LABEL: @test_subf_negzero(
//  CHECK-SAME: %[[ARG0:.+]]: f16
func.func @test_subf_negzero(%arg0 : f16) -> f16 {
  // CHECK-NEXT:  %[[X:.+]] = arith.negf %[[ARG0]] : f16
  // CHECK-NEXT:  return %[[X]] : f16
  %c-0 = arith.constant -0.0 : f16
  %0 = arith.subf %c-0, %arg0 : f16
  return %0 : f16
}

// subf(+0, x) must NOT fold to negf(x)
// CHECK-LABEL: @test_subf_poszero_no_negf(
//  CHECK-SAME: %[[ARG0:.+]]: f16
func.func @test_subf_poszero_no_negf(%arg0 : f16) -> f16 {
  // CHECK-DAG:   %[[C0:.+]] = arith.constant 0.0
  // CHECK-NEXT:  %[[X:.+]] = arith.subf %[[C0]], %[[ARG0]] : f16
  // CHECK-NEXT:  return %[[X]] : f16
  %c0 = arith.constant 0.0 : f16
  %0 = arith.subf %c0, %arg0 : f16
  return %0 : f16
}

// CHECK-LABEL: @test_subf_negzero_splat(
//  CHECK-SAME: %[[ARG0:.+]]: vector<4xf32>
func.func @test_subf_negzero_splat(%arg0 : vector<4xf32>) -> vector<4xf32> {
  // CHECK-NEXT:  %[[X:.+]] = arith.negf %[[ARG0]] : vector<4xf32>
  // CHECK-NEXT:  return %[[X]] : vector<4xf32>
  %c-0 = arith.constant dense<-0.0> : vector<4xf32>
  %0 = arith.subf %c-0, %arg0 : vector<4xf32>
  return %0 : vector<4xf32>
}

// -----

// CHECK-LABEL: @test_mulf(
func.func @test_mulf(%arg0 : f32) -> (f32, f32, f32, f32) {
  // CHECK-DAG:   %[[C2:.+]] = arith.constant 2.0
  // CHECK-DAG:   %[[C4:.+]] = arith.constant 4.0
  // CHECK-NEXT:  %[[X:.+]] = arith.mulf %arg0, %[[C2]]
  // CHECK-NEXT:  return %[[X]], %arg0, %arg0, %[[C4]]
  %c1 = arith.constant 1.0 : f32
  %c2 = arith.constant 2.0 : f32
  %0 = arith.mulf %c2, %arg0 : f32
  %1 = arith.mulf %arg0, %c1 : f32
  %2 = arith.mulf %c1, %arg0 : f32
  %3 = arith.mulf %c2, %c2 : f32
  return %0, %1, %2, %3 : f32, f32, f32, f32
}

// CHECK-LABEL: @test_mulf1(
func.func @test_mulf1(%arg0 : f32, %arg1 : f32) -> (f32) {
  // CHECK-NEXT:  %[[X:.+]] = arith.mulf %arg0, %arg1 : f32
  // CHECK-NEXT:  return %[[X]]
  %0 = arith.negf %arg0 : f32
  %1 = arith.negf %arg1 : f32
  %2 = arith.mulf %0, %1 : f32
  return %2 : f32
}

// CHECK-LABEL: @test_mulf2(
func.func @test_mulf2(%arg0 : f32) -> (f32, f32) {
  // CHECK-DAG:  %[[C0:.+]] = arith.constant 0.000000e+00 : f32
  // CHECK-DAG:  %[[C0n:.+]] = arith.constant -0.000000e+00 : f32
  // CHECK-NEXT:  return %[[C0]], %[[C0n]]
  %c0 = arith.constant 0.0 : f32
  %c0n = arith.constant -0.0 : f32
  %0 = arith.mulf %c0, %arg0 fastmath<nnan,nsz> : f32
  %1 = arith.mulf %c0n, %arg0 fastmath<nnan,nsz> : f32
  return %0, %1 : f32, f32
}

// -----

// CHECK-LABEL: @test_divf(
func.func @test_divf(%arg0 : f64) -> (f64, f64) {
  // CHECK-NEXT:  %[[C5:.+]] = arith.constant 5.000000e-01
  // CHECK-NEXT:   return %arg0, %[[C5]]
  %c1 = arith.constant 1.0 : f64
  %c2 = arith.constant 2.0 : f64
  %0 = arith.divf %arg0, %c1 : f64
  %1 = arith.divf %c1, %c2 : f64
  return %0, %1 : f64, f64
}

// CHECK-LABEL: @test_divf1(
func.func @test_divf1(%arg0 : f32, %arg1 : f32) -> (f32) {
  // CHECK-NEXT:  %[[X:.+]] = arith.divf %arg0, %arg1 : f32
  // CHECK-NEXT:  return %[[X]]
  %0 = arith.negf %arg0 : f32
  %1 = arith.negf %arg1 : f32
  %2 = arith.divf %0, %1 : f32
  return %2 : f32
}

// -----

// Verify that constant folding respects rounding modes. 1.0000001 + 1.0 is not
// exactly representable in f32. With upward rounding, the result is rounded up,
// and with downward rounding it is rounded down.
// CHECK-LABEL: @test_addf_rounding_mode(
// CHECK-SAME: %[[ARG0:.+]]: f32
func.func @test_addf_rounding_mode(%arg0 : f32) -> (f32, f32, f32) {
  // CHECK-DAG:  %[[UP:.+]] = arith.constant 2.00000024 : f32
  // CHECK-DAG:  %[[DOWN:.+]] = arith.constant 2.000000e+00 : f32
  // CHECK-NEXT: return %[[ARG0]], %[[UP]], %[[DOWN]]
  %a = arith.constant 1.0000001 : f32
  %b = arith.constant 1.0 : f32
  // addf(x, -0) folds under round-to-nearest-even.
  %c_neg0 = arith.constant -0.0 : f32
  %0 = arith.addf %arg0, %c_neg0 to_nearest_even : f32
  %1 = arith.addf %a, %b upward : f32
  %2 = arith.addf %a, %b downward : f32
  return %0, %1, %2 : f32, f32, f32
}

// -----

// CHECK-LABEL: @test_addf_downward_zero(
// CHECK-SAME: %[[ARG:.+]]: f32
func.func @test_addf_downward_zero(%arg0: f32) -> (f32, f32, f32) {
  // CHECK:      %[[NZ:.+]] = arith.constant -0.000000e+00 : f32
  // CHECK-NEXT: %[[SUM:.+]] = arith.addf %[[ARG]], %[[NZ]] downward : f32
  // CHECK-NEXT: return %[[SUM]], %[[NZ]], %[[ARG]]
  %pz = arith.constant 0.0 : f32
  %nz = arith.constant -0.0 : f32
  %sum = arith.addf %arg0, %nz downward : f32
  %zeros = arith.addf %pz, %nz downward : f32
  %nsz = arith.addf %arg0, %nz downward fastmath<nsz> : f32
  return %sum, %zeros, %nsz : f32, f32, f32
}

// -----

// CHECK-LABEL: @test_addf_negf(
//  CHECK-SAME: %[[ARG0:.+]]: f32, %[[ARG1:.+]]: f32
func.func @test_addf_negf(%arg0 : f32, %arg1 : f32) -> (f32, f32) {
  // CHECK-DAG:  %[[X:.+]] = arith.subf %[[ARG1]], %[[ARG0]] : f32
  // CHECK-DAG:  %[[Y:.+]] = arith.subf %[[ARG0]], %[[ARG1]] : f32
  // CHECK:      return %[[X]], %[[Y]]
  %0 = arith.negf %arg0 : f32
  %1 = arith.addf %0, %arg1 : f32
  %2 = arith.negf %arg1 : f32
  %3 = arith.addf %arg0, %2 : f32
  return %1, %3 : f32, f32
}

// -----

// CHECK-LABEL: @test_addf_negf_vec(
//  CHECK-SAME: %[[ARG0:.+]]: vector<2xf64>, %[[ARG1:.+]]: vector<2xf64>
func.func @test_addf_negf_vec(%arg0 : vector<2xf64>, %arg1 : vector<2xf64>)
    -> (vector<2xf64>, vector<2xf64>) {
  // CHECK-DAG:  %[[X:.+]] = arith.subf %[[ARG1]], %[[ARG0]] : vector<2xf64>
  // CHECK-DAG:  %[[Y:.+]] = arith.subf %[[ARG0]], %[[ARG1]] : vector<2xf64>
  // CHECK:      return %[[X]], %[[Y]]
  %0 = arith.negf %arg0 : vector<2xf64>
  %1 = arith.addf %0, %arg1 : vector<2xf64>
  %2 = arith.negf %arg1 : vector<2xf64>
  %3 = arith.addf %arg0, %2 : vector<2xf64>
  return %1, %3 : vector<2xf64>, vector<2xf64>
}

// -----

// CHECK-LABEL: @test_addf_negf_fastmath(
//  CHECK-SAME: %[[X:.+]]: f32, %[[Y:.+]]: f32
func.func @test_addf_negf_fastmath(%x : f32, %y : f32) -> (f32, f32) {
  // CHECK-DAG:  %[[A:.+]] = arith.subf %[[Y]], %[[X]] fastmath<nnan,nsz> : f32
  // CHECK-DAG:  %[[B:.+]] = arith.subf %[[Y]], %[[X]] fastmath<reassoc> : f32
  // CHECK:      return %[[A]], %[[B]]
  %n = arith.negf %x : f32
  %0 = arith.addf %n, %y fastmath<nnan,nsz> : f32
  %1 = arith.addf %y, %n fastmath<reassoc> : f32
  return %0, %1 : f32, f32
}

// -----

// CHECK-LABEL: @test_addf_negf_rounding_mode(
//  CHECK-SAME: %[[X:.+]]: f32, %[[Y:.+]]: f32
func.func @test_addf_negf_rounding_mode(%x : f32, %y : f32) -> (f32, f32) {
  // CHECK-DAG:  %[[A:.+]] = arith.subf %[[Y]], %[[X]] downward : f32
  // CHECK-DAG:  %[[B:.+]] = arith.subf %[[Y]], %[[X]] upward : f32
  // CHECK:      return %[[A]], %[[B]]
  %n = arith.negf %x : f32
  %0 = arith.addf %n, %y downward : f32
  %1 = arith.addf %y, %n upward : f32
  return %0, %1 : f32, f32
}

// -----

// CHECK-LABEL: @test_subf_rounding_mode(
// CHECK-SAME: %[[ARG0:.+]]: f32
func.func @test_subf_rounding_mode(%arg0 : f32) -> (f32, f32, f32, f32, f32, f32) {
  // CHECK-DAG:  %[[PZ:.+]] = arith.constant 0.000000e+00 : f32
  // CHECK-DAG:  %[[NZ:.+]] = arith.constant -0.000000e+00 : f32
  // CHECK-DAG:  %[[UP:.+]] = arith.constant 2.00000024 : f32
  // CHECK-DAG:  %[[DOWN:.+]] = arith.constant 2.000000e+00 : f32
  // CHECK:      %[[SUB:.+]] = arith.subf %[[ARG0]], %[[PZ]] downward : f32
  // CHECK:      %[[NEG:.+]] = arith.subf %[[NZ]], %[[ARG0]] downward : f32
  // CHECK-NEXT: return %[[SUB]], %[[UP]], %[[DOWN]], %[[NEG]], %[[ARG0]], %[[ARG0]]
  %a = arith.constant 1.0000001 : f32
  %b = arith.constant -1.0 : f32
  // With downward rounding, +0 - +0 is -0.
  %c0 = arith.constant 0.0 : f32
  %0 = arith.subf %arg0, %c0 downward : f32
  %1 = arith.subf %a, %b upward : f32
  %2 = arith.subf %a, %b downward : f32
  // subf(-0, x) must NOT fold to negf when a custom rounding mode is set.
  %c-0 = arith.constant -0.0 : f32
  %3 = arith.subf %c-0, %arg0 downward : f32
  %4 = arith.subf %arg0, %c0 upward : f32
  %5 = arith.subf %arg0, %c0 downward fastmath<nsz> : f32
  return %0, %1, %2, %3, %4, %5 : f32, f32, f32, f32, f32, f32
}

// -----

// CHECK-LABEL: @test_mulf_rounding_mode(
// CHECK-SAME: %[[ARG0:.+]]: f32
func.func @test_mulf_rounding_mode(%arg0 : f32) -> (f32, f32, f32) {
  // CHECK-DAG:  %[[UP:.+]] = arith.constant 3.00000048 : f32
  // CHECK-DAG:  %[[DOWN:.+]] = arith.constant 3.00000024 : f32
  // CHECK-NEXT: return %[[ARG0]], %[[UP]], %[[DOWN]]
  %a = arith.constant 1.0000001 : f32
  %b = arith.constant 3.0 : f32
  // mulf(x, 1) folds even with a rounding mode.
  %c1 = arith.constant 1.0 : f32
  %0 = arith.mulf %arg0, %c1 upward : f32
  %1 = arith.mulf %a, %b upward : f32
  %2 = arith.mulf %a, %b downward : f32
  return %0, %1, %2 : f32, f32, f32
}

// -----

// CHECK-LABEL: @test_divf_rounding_mode(
// CHECK-SAME: %[[ARG0:.+]]: f32
func.func @test_divf_rounding_mode(%arg0 : f32) -> (f32, f32, f32) {
  // CHECK-DAG:  %[[UP:.+]] = arith.constant 0.333333343 : f32
  // CHECK-DAG:  %[[DOWN:.+]] = arith.constant 0.333333313 : f32
  // CHECK-NEXT: return %[[ARG0]], %[[UP]], %[[DOWN]]
  %a = arith.constant 1.0 : f32
  %b = arith.constant 3.0 : f32
  // divf(x, 1) folds even with a rounding mode.
  %c1 = arith.constant 1.0 : f32
  %0 = arith.divf %arg0, %c1 toward_zero : f32
  %1 = arith.divf %a, %b upward : f32
  %2 = arith.divf %a, %b downward : f32
  return %0, %1, %2 : f32, f32, f32
}

// -----

func.func @fold_divui_of_muli_0(%arg0 : index, %arg1 : index) -> index {
  %0 = arith.muli %arg0, %arg1 overflow<nuw> : index
  %1 = arith.divui %0, %arg0 : index
  return %1 : index
}
// CHECK-LABEL: func @fold_divui_of_muli_0(
//  CHECK-SAME:     %[[ARG0:.+]]: index,
//  CHECK-SAME:     %[[ARG1:.+]]: index)
//       CHECK:   return %[[ARG1]]

func.func @fold_divui_of_muli_1(%arg0 : index, %arg1 : index) -> index {
  %0 = arith.muli %arg0, %arg1 overflow<nuw> : index
  %1 = arith.divui %0, %arg1 : index
  return %1 : index
}
// CHECK-LABEL: func @fold_divui_of_muli_1(
//  CHECK-SAME:     %[[ARG0:.+]]: index,
//  CHECK-SAME:     %[[ARG1:.+]]: index)
//       CHECK:   return %[[ARG0]]

func.func @fold_divsi_of_muli_0(%arg0 : index, %arg1 : index) -> index {
  %0 = arith.muli %arg0, %arg1 overflow<nsw> : index
  %1 = arith.divsi %0, %arg0 : index
  return %1 : index
}
// CHECK-LABEL: func @fold_divsi_of_muli_0(
//  CHECK-SAME:     %[[ARG0:.+]]: index,
//  CHECK-SAME:     %[[ARG1:.+]]: index)
//       CHECK:   return %[[ARG1]]

func.func @fold_divsi_of_muli_1(%arg0 : index, %arg1 : index) -> index {
  %0 = arith.muli %arg0, %arg1 overflow<nsw> : index
  %1 = arith.divsi %0, %arg1 : index
  return %1 : index
}
// CHECK-LABEL: func @fold_divsi_of_muli_1(
//  CHECK-SAME:     %[[ARG0:.+]]: index,
//  CHECK-SAME:     %[[ARG1:.+]]: index)
//       CHECK:   return %[[ARG0]]

// Do not fold divui(mul(a, v), v) -> a with nuw attribute.
func.func @no_fold_divui_of_muli(%arg0 : index, %arg1 : index) -> index {
  %0 = arith.muli %arg0, %arg1 : index
  %1 = arith.divui %0, %arg0 : index
  return %1 : index
}
// CHECK-LABEL: func @no_fold_divui_of_muli
//       CHECK:   %[[T0:.+]] = arith.muli
//       CHECK:   %[[T1:.+]] = arith.divui %[[T0]],
//       CHECK:   return %[[T1]]

// Do not fold divsi(mul(a, v), v) -> a with nuw attribute.
func.func @no_fold_divsi_of_muli(%arg0 : index, %arg1 : index) -> index {
  %0 = arith.muli %arg0, %arg1 : index
  %1 = arith.divsi %0, %arg0 : index
  return %1 : index
}
// CHECK-LABEL: func @no_fold_divsi_of_muli
//       CHECK:   %[[T0:.+]] = arith.muli
//       CHECK:   %[[T1:.+]] = arith.divsi %[[T0]],
//       CHECK:   return %[[T1]]

// -----

// CHECK-LABEL: func @divui_zero_dividend
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]]
func.func @divui_zero_dividend(%arg0 : i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = arith.divui %c0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @divsi_zero_dividend
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]]
func.func @divsi_zero_dividend(%arg0 : i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = arith.divsi %c0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @divui_self
//       CHECK:   %[[C1:.+]] = arith.constant 1 : i32
//       CHECK:   return %[[C1]]
func.func @divui_self(%arg0 : i32) -> i32 {
  %0 = arith.divui %arg0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @divsi_self
//       CHECK:   %[[C1:.+]] = arith.constant 1 : i32
//       CHECK:   return %[[C1]]
func.func @divsi_self(%arg0 : i32) -> i32 {
  %0 = arith.divsi %arg0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @ceildivui_self
//       CHECK:   %[[C1:.+]] = arith.constant 1 : i32
//       CHECK:   return %[[C1]]
func.func @ceildivui_self(%arg0 : i32) -> i32 {
  %0 = arith.ceildivui %arg0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @ceildivsi_self
//       CHECK:   %[[C1:.+]] = arith.constant 1 : i32
//       CHECK:   return %[[C1]]
func.func @ceildivsi_self(%arg0 : i32) -> i32 {
  %0 = arith.ceildivsi %arg0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @floordivsi_self
//       CHECK:   %[[C1:.+]] = arith.constant 1 : i32
//       CHECK:   return %[[C1]]
func.func @floordivsi_self(%arg0 : i32) -> i32 {
  %0 = arith.floordivsi %arg0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: func @remui_self_and_zero
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]], %[[C0]]
func.func @remui_self_and_zero(%arg0 : i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %0 = arith.remui %arg0, %arg0 : i32
  %1 = arith.remui %c0, %arg0 : i32
  return %0, %1 : i32, i32
}

// CHECK-LABEL: func @remsi_self_and_zero
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]], %[[C0]]
func.func @remsi_self_and_zero(%arg0 : i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %0 = arith.remsi %arg0, %arg0 : i32
  %1 = arith.remsi %c0, %arg0 : i32
  return %0, %1 : i32, i32
}

// CHECK-LABEL: func @divui_self_vector
//       CHECK:   %[[C1:.+]] = arith.constant dense<1> : vector<4xi32>
//       CHECK:   return %[[C1]]
func.func @divui_self_vector(%arg0 : vector<4xi32>) -> vector<4xi32> {
  %0 = arith.divui %arg0, %arg0 : vector<4xi32>
  return %0 : vector<4xi32>
}

// CHECK-LABEL: func @ceildivui_ceildivsi_floordivsi_zero_dividend
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]], %[[C0]], %[[C0]]
func.func @ceildivui_ceildivsi_floordivsi_zero_dividend(%arg0 : i32)
    -> (i32, i32, i32) {
  %c0 = arith.constant 0 : i32
  %0 = arith.ceildivui %c0, %arg0 : i32
  %1 = arith.ceildivsi %c0, %arg0 : i32
  %2 = arith.floordivsi %c0, %arg0 : i32
  return %0, %1, %2 : i32, i32, i32
}

// Distinct operands must not fold to the self identity.
// CHECK-LABEL: func @divsi_distinct_no_fold
//       CHECK:   arith.divsi
func.func @divsi_distinct_no_fold(%arg0 : i32, %arg1 : i32) -> i32 {
  %0 = arith.divsi %arg0, %arg1 : i32
  return %0 : i32
}

// A dynamic shape must bail out of the self/zero-dividend constant folds.
// CHECK-LABEL: func @div_rem_self_dynamic_no_fold
//       CHECK:   arith.divui
//       CHECK:   arith.remui
func.func @div_rem_self_dynamic_no_fold(%arg0 : tensor<?xi32>)
    -> (tensor<?xi32>, tensor<?xi32>) {
  %0 = arith.divui %arg0, %arg0 : tensor<?xi32>
  %1 = arith.remui %arg0, %arg0 : tensor<?xi32>
  return %0, %1 : tensor<?xi32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: @test_cmpf(
func.func @test_cmpf(%arg0 : f32) -> (i1, i1, i1, i1) {
//   CHECK-DAG:   %[[T:.*]] = arith.constant true
//   CHECK-DAG:   %[[F:.*]] = arith.constant false
//       CHECK:   return %[[F]], %[[F]], %[[T]], %[[T]]
  %nan = arith.constant 0x7fffffff : f32
  %0 = arith.cmpf olt, %nan, %arg0 : f32
  %1 = arith.cmpf olt, %arg0, %nan : f32
  %2 = arith.cmpf ugt, %nan, %arg0 : f32
  %3 = arith.cmpf ugt, %arg0, %nan : f32
  return %0, %1, %2, %3 : i1, i1, i1, i1
}

// -----

// CHECK-LABEL: @cmpf_ord_nnan(
//       CHECK:   %[[T:.*]] = arith.constant true
//       CHECK:   return %[[T]]
func.func @cmpf_ord_nnan(%arg0 : f32, %arg1 : f32) -> i1 {
  %0 = arith.cmpf ord, %arg0, %arg1 fastmath<nnan> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_uno_nnan(
//       CHECK:   %[[F:.*]] = arith.constant false
//       CHECK:   return %[[F]]
func.func @cmpf_uno_nnan(%arg0 : f32) -> i1 {
  %0 = arith.cmpf uno, %arg0, %arg0 fastmath<nnan> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_uno_ninf(
//       CHECK:   %[[R:.*]] = arith.cmpf uno, %arg0, %arg0 fastmath<ninf> : f32
//       CHECK:   return %[[R]]
func.func @cmpf_uno_ninf(%arg0 : f32) -> i1 {
  %0 = arith.cmpf uno, %arg0, %arg0 fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_oeq_inf_ninf(
//       CHECK:   %[[F:.*]] = arith.constant false
//       CHECK:   return %[[F]]
func.func @cmpf_oeq_inf_ninf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf oeq, %arg0, %inf fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_oeq_neg_inf_ninf(
//       CHECK:   %[[F:.*]] = arith.constant false
//       CHECK:   return %[[F]]
func.func @cmpf_oeq_neg_inf_ninf(%arg0 : f32) -> i1 {
  %neg_inf = arith.constant 0xFF800000 : f32
  %0 = arith.cmpf oeq, %arg0, %neg_inf fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_une_inf_ninf(
//       CHECK:   %[[T:.*]] = arith.constant true
//       CHECK:   return %[[T]]
func.func @cmpf_une_inf_ninf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf une, %arg0, %inf fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_inf_olt_ninf(
//       CHECK:   %[[F:.*]] = arith.constant false
//       CHECK:   return %[[F]]
func.func @cmpf_inf_olt_ninf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf olt, %inf, %arg0 fastmath<ninf> : f32
  return %0 : i1
}

// A NaN operand would make the comparison false, so ninf alone is not enough.
// CHECK-LABEL: @cmpf_olt_inf_ninf(
//       CHECK:   %[[INF:.*]] = arith.constant 0x7F800000 : f32
//       CHECK:   %[[R:.*]] = arith.cmpf olt, %arg0, %[[INF]] fastmath<ninf> : f32
//       CHECK:   return %[[R]]
func.func @cmpf_olt_inf_ninf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf olt, %arg0, %inf fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_olt_inf_nnan_ninf(
//       CHECK:   %[[T:.*]] = arith.constant true
//       CHECK:   return %[[T]]
func.func @cmpf_olt_inf_nnan_ninf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf olt, %arg0, %inf fastmath<nnan,ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_uge_inf_ninf(
//       CHECK:   %[[INF:.*]] = arith.constant 0x7F800000 : f32
//       CHECK:   %[[R:.*]] = arith.cmpf uge, %arg0, %[[INF]] fastmath<ninf> : f32
//       CHECK:   return %[[R]]
func.func @cmpf_uge_inf_ninf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf uge, %arg0, %inf fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_oeq_finite_ninf(
//       CHECK:   %[[CST:.*]] = arith.constant 1.000000e+00 : f32
//       CHECK:   %[[R:.*]] = arith.cmpf oeq, %arg0, %[[CST]] fastmath<ninf> : f32
//       CHECK:   return %[[R]]
func.func @cmpf_oeq_finite_ninf(%arg0 : f32) -> i1 {
  %cst = arith.constant 1.0 : f32
  %0 = arith.cmpf oeq, %arg0, %cst fastmath<ninf> : f32
  return %0 : i1
}

// CHECK-LABEL: @cmpf_oeq_inf_no_fmf(
//       CHECK:   %[[INF:.*]] = arith.constant 0x7F800000 : f32
//       CHECK:   %[[R:.*]] = arith.cmpf oeq, %arg0, %[[INF]] : f32
//       CHECK:   return %[[R]]
func.func @cmpf_oeq_inf_no_fmf(%arg0 : f32) -> i1 {
  %inf = arith.constant 0x7F800000 : f32
  %0 = arith.cmpf oeq, %arg0, %inf : f32
  return %0 : i1
}

// -----

// CHECK-LABEL: @constant_FPtoUI(
func.func @constant_FPtoUI() -> i32 {
  // CHECK: %[[C0:.+]] = arith.constant 2 : i32
  // CHECK: return %[[C0]]
  %c0 = arith.constant 2.0 : f32
  %res = arith.fptoui %c0 : f32 to i32
  return %res : i32
}

// CHECK-LABEL: @constant_FPtoUI_splat(
func.func @constant_FPtoUI_splat() -> vector<4xi32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<2> : vector<4xi32>
  // CHECK: return %[[C0]]
  %c0 = arith.constant 2.0 : f32
  %splat = vector.broadcast %c0 : f32 to vector<4xf32>
  %res = arith.fptoui %splat : vector<4xf32> to vector<4xi32>
  return %res : vector<4xi32>
}

// CHECK-LABEL: @constant_FPtoUI_vector(
func.func @constant_FPtoUI_vector() -> vector<4xi32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<[1, 3, 5, 7]> : vector<4xi32>
  // CHECK: return %[[C0]]
  %vector = arith.constant dense<[1.0, 3.0, 5.0, 7.0]> : vector<4xf32>
  %res = arith.fptoui %vector : vector<4xf32> to vector<4xi32>
  return %res : vector<4xi32>
}

// -----
// CHECK-LABEL: @invalid_constant_FPtoUI(
func.func @invalid_constant_FPtoUI() -> i32 {
  // CHECK: %[[C0:.+]] = arith.constant -2.000000e+00 : f32
  // CHECK: %[[C1:.+]] = arith.fptoui %[[C0]] : f32 to i32
  // CHECK: return %[[C1]]
  %c0 = arith.constant -2.0 : f32
  %res = arith.fptoui %c0 : f32 to i32
  return %res : i32
}

// -----
// CHECK-LABEL: @constant_FPtoSI(
func.func @constant_FPtoSI() -> i32 {
  // CHECK: %[[C0:.+]] = arith.constant -2 : i32
  // CHECK: return %[[C0]]
  %c0 = arith.constant -2.0 : f32
  %res = arith.fptosi %c0 : f32 to i32
  return %res : i32
}

// CHECK-LABEL: @constant_FPtoSI_splat(
func.func @constant_FPtoSI_splat() -> vector<4xi32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<-2> : vector<4xi32>
  // CHECK: return %[[C0]]
  %c0 = arith.constant -2.0 : f32
  %splat = vector.broadcast %c0 : f32 to vector<4xf32>
  %res = arith.fptosi %splat : vector<4xf32> to vector<4xi32>
  return %res : vector<4xi32>
}

// CHECK-LABEL: @constant_FPtoSI_vector(
func.func @constant_FPtoSI_vector() -> vector<4xi32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<[-1, -3, -5, -7]> : vector<4xi32>
  // CHECK: return %[[C0]]
  %vector = arith.constant dense<[-1.0, -3.0, -5.0, -7.0]> : vector<4xf32>
  %res = arith.fptosi %vector : vector<4xf32> to vector<4xi32>
  return %res : vector<4xi32>
}

// -----
// CHECK-LABEL: @invalid_constant_FPtoSI(
func.func @invalid_constant_FPtoSI() -> i8 {
  // CHECK: %[[C0:.+]] = arith.constant 2.000000e+10 : f32
  // CHECK: %[[C1:.+]] = arith.fptosi %[[C0]] : f32 to i8
  // CHECK: return %[[C1]]
  %c0 = arith.constant 2.0e10 : f32
  %res = arith.fptosi %c0 : f32 to i8
  return %res : i8
}

// CHECK-LABEL: @constant_SItoFP(
func.func @constant_SItoFP() -> f32 {
  // CHECK: %[[C0:.+]] = arith.constant -2.000000e+00 : f32
  // CHECK: return %[[C0]]
  %c0 = arith.constant -2 : i32
  %res = arith.sitofp %c0 : i32 to f32
  return %res : f32
}

// CHECK-LABEL: @constant_SItoFP_splat(
func.func @constant_SItoFP_splat() -> vector<4xf32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<2.000000e+00> : vector<4xf32>
  // CHECK: return %[[C0]]
  %c0 = arith.constant 2 : i32
  %splat = vector.broadcast %c0 : i32 to vector<4xi32>
  %res = arith.sitofp %splat : vector<4xi32> to vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @constant_SItoFP_vector(
func.func @constant_SItoFP_vector() -> vector<4xf32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<[1.000000e+00, 3.000000e+00, 5.000000e+00, 7.000000e+00]> : vector<4xf32>
  // CHECK: return %[[C0]]
  %vector = arith.constant dense<[1, 3, 5, 7]> : vector<4xi32>
  %res = arith.sitofp %vector : vector<4xi32> to vector<4xf32>
  return %res : vector<4xf32>
}

// -----
// CHECK-LABEL: @constant_UItoFP(
func.func @constant_UItoFP() -> f32 {
  // CHECK: %[[C0:.+]] = arith.constant 2.000000e+00 : f32
  // CHECK: return %[[C0]]
  %c0 = arith.constant 2 : i32
  %res = arith.uitofp %c0 : i32 to f32
  return %res : f32
}

// CHECK-LABEL: @constant_UItoFP_splat(
func.func @constant_UItoFP_splat() -> vector<4xf32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<2.000000e+00> : vector<4xf32>
  // CHECK: return %[[C0]]
  %c0 = arith.constant 2 : i32
  %splat = vector.broadcast %c0 : i32 to vector<4xi32>
  %res = arith.uitofp %splat : vector<4xi32> to vector<4xf32>
  return %res : vector<4xf32>
}

// CHECK-LABEL: @constant_UItoFP_vector(
func.func @constant_UItoFP_vector() -> vector<4xf32> {
  // CHECK: %[[C0:.+]] = arith.constant dense<[1.000000e+00, 3.000000e+00, 5.000000e+00, 7.000000e+00]> : vector<4xf32>
  // CHECK: return %[[C0]]
  %vector = arith.constant dense<[1, 3, 5, 7]> : vector<4xi32>
  %res = arith.uitofp %vector : vector<4xi32> to vector<4xf32>
  return %res : vector<4xf32>
}

// -----

// Tests rewritten from https://github.com/llvm/llvm-project/blob/main/llvm/test/Transforms/InstCombine/2008-11-08-FCmp.ll
// When inst combining an FCMP with the LHS coming from a arith.uitofp instruction, we
// can lower it to signed ICMP instructions.

// CHECK-LABEL: @test1(
// CHECK-SAME: %[[arg0:.+]]:
func.func @test1(%arg0: i32) -> i1 {
  %cst = arith.constant 0.000000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf ole, %1, %cst : f64
  // CHECK: %[[c0:.+]] = arith.constant 0 : i32
  // CHECK: arith.cmpi ule, %[[arg0]], %[[c0]] : i32
  return %2 : i1
}

// CHECK-LABEL: @test2(
// CHECK-SAME: %[[arg0:.+]]:
func.func @test2(%arg0: i32) -> i1 {
  %cst = arith.constant 0.000000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf olt, %1, %cst : f64
  return %2 : i1
  // CHECK: %[[c0:.+]] = arith.constant 0 : i32
  // CHECK: arith.cmpi ult, %[[arg0]], %[[c0]] : i32
}

// CHECK-LABEL: @test3(
// CHECK-SAME: %[[arg0:.+]]:
func.func @test3(%arg0: i32) -> i1 {
  %cst = arith.constant 0.000000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf oge, %1, %cst : f64
  return %2 : i1
  // CHECK: %[[c0:.+]] = arith.constant 0 : i32
  // CHECK: arith.cmpi uge, %[[arg0]], %[[c0]] : i32
}

// CHECK-LABEL: @test4(
// CHECK-SAME: %[[arg0:.+]]:
func.func @test4(%arg0: i32) -> i1 {
  %cst = arith.constant 0.000000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf ogt, %1, %cst : f64
  // CHECK: %[[c0:.+]] = arith.constant 0 : i32
  // CHECK: arith.cmpi ugt, %[[arg0]], %[[c0]] : i32
  return %2 : i1
}

// CHECK-LABEL: @test5(
func.func @test5(%arg0: i32) -> i1 {
  %cst = arith.constant -4.400000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf ogt, %1, %cst : f64
  return %2 : i1
  // CHECK: %[[true:.+]] = arith.constant true
  // CHECK: return %[[true]] : i1
}

// CHECK-LABEL: @test6(
func.func @test6(%arg0: i32) -> i1 {
  %cst = arith.constant -4.400000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf olt, %1, %cst : f64
  return %2 : i1
  // CHECK: %[[false:.+]] = arith.constant false
  // CHECK: return %[[false]] : i1
}

// Check that optimizing unsigned >= comparisons correctly distinguishes
// positive and negative constants.
// CHECK-LABEL: @test7(
// CHECK-SAME: %[[arg0:.+]]:
func.func @test7(%arg0: i32) -> i1 {
  %cst = arith.constant 3.200000e+00 : f64
  %1 = arith.uitofp %arg0: i32 to f64
  %2 = arith.cmpf oge, %1, %cst : f64
  return %2 : i1
  // CHECK: %[[c3:.+]] = arith.constant 3 : i32
  // CHECK: arith.cmpi ugt, %[[arg0]], %[[c3]] : i32
}

// -----

// Integer conversion can produce NaN in formats without infinities. For
// example, x = 1000 produces NaN here, so the results are false, true, false,
// and true, respectively. Comparing x against integer zero would be incorrect.
// CHECK-LABEL: @cmpf_sitofp_nan_overflow(
// CHECK: %[[FP:.*]] = arith.sitofp %arg0 : i32 to f8E4M3FN
// CHECK: %[[GT:.*]] = arith.cmpf ogt, %[[FP]], %{{.*}} : f8E4M3FN
// CHECK: %[[EQ:.*]] = arith.cmpf ueq, %[[FP]], %{{.*}} : f8E4M3FN
// CHECK: %[[ORD:.*]] = arith.cmpf ord, %[[FP]], %{{.*}} : f8E4M3FN
// CHECK: %[[UNO:.*]] = arith.cmpf uno, %[[FP]], %{{.*}} : f8E4M3FN
// CHECK: return %[[GT]], %[[EQ]], %[[ORD]], %[[UNO]]
func.func @cmpf_sitofp_nan_overflow(%x: i32) -> (i1, i1, i1, i1) {
  %zero = arith.constant 0.0 : f8E4M3FN
  %fp = arith.sitofp %x : i32 to f8E4M3FN
  %gt = arith.cmpf ogt, %fp, %zero : f8E4M3FN
  %eq = arith.cmpf ueq, %fp, %zero : f8E4M3FN
  %ord = arith.cmpf ord, %fp, %zero : f8E4M3FN
  %uno = arith.cmpf uno, %fp, %zero : f8E4M3FN
  return %gt, %eq, %ord, %uno : i1, i1, i1, i1
}

// The formats that encode NaN as negative zero have the same overflow issue.
// x = 65536 overflows each of these conversions to NaN.
// CHECK-LABEL: @cmpf_uitofp_fnuz_overflow(
// CHECK: %[[FP5:.*]] = arith.uitofp %arg0 : i32 to f8E5M2FNUZ
// CHECK: %[[R5:.*]] = arith.cmpf ueq, %[[FP5]], %{{.*}} : f8E5M2FNUZ
// CHECK: %[[FP4:.*]] = arith.uitofp %arg0 : i32 to f8E4M3FNUZ
// CHECK: %[[R4:.*]] = arith.cmpf one, %[[FP4]], %{{.*}} : f8E4M3FNUZ
// CHECK: %[[FP11:.*]] = arith.uitofp %arg0 : i32 to f8E4M3B11FNUZ
// CHECK: %[[R11:.*]] = arith.cmpf ord, %[[FP11]], %{{.*}} : f8E4M3B11FNUZ
// CHECK: return %[[R5]], %[[R4]], %[[R11]]
func.func @cmpf_uitofp_fnuz_overflow(%x: i32) -> (i1, i1, i1) {
  %zero5 = arith.constant 0.0 : f8E5M2FNUZ
  %zero4 = arith.constant 0.0 : f8E4M3FNUZ
  %zero11 = arith.constant 0.0 : f8E4M3B11FNUZ
  %fp5 = arith.uitofp %x : i32 to f8E5M2FNUZ
  %r5 = arith.cmpf ueq, %fp5, %zero5 : f8E5M2FNUZ
  %fp4 = arith.uitofp %x : i32 to f8E4M3FNUZ
  %r4 = arith.cmpf one, %fp4, %zero4 : f8E4M3FNUZ
  %fp11 = arith.uitofp %x : i32 to f8E4M3B11FNUZ
  %r11 = arith.cmpf ord, %fp11, %zero11 : f8E4M3B11FNUZ
  return %r5, %r4, %r11 : i1, i1, i1
}

// The unsigned floating-point format can also overflow to NaN, e.g. x = 131072.
// CHECK-LABEL: @cmpf_uitofp_unsigned_nan_overflow(
// CHECK: %[[FP:.*]] = arith.uitofp %arg0 : i32 to f8E5M3FNU
// CHECK: %[[R:.*]] = arith.cmpf ueq, %[[FP]], %{{.*}} : f8E5M3FNU
// CHECK: return %[[R]]
func.func @cmpf_uitofp_unsigned_nan_overflow(%x: i32) -> i1 {
  %zero = arith.constant 0.0 : f8E5M3FNU
  %fp = arith.uitofp %x : i32 to f8E5M3FNU
  %r = arith.cmpf ueq, %fp, %zero : f8E5M3FNU
  return %r : i1
}

// Computing the floating-point representation of the signed integer minimum
// must not crash for a format that cannot represent negative values.
// CHECK-LABEL: @cmpf_sitofp_unsigned_format(
// CHECK: %[[FP:.*]] = arith.sitofp %arg0 : i32 to f8E5M3FNU
// CHECK: %[[R:.*]] = arith.cmpf ogt, %[[FP]], %{{.*}} : f8E5M3FNU
// CHECK: return %[[R]]
func.func @cmpf_sitofp_unsigned_format(%x: i32) -> i1 {
  %zero = arith.constant 0.0 : f8E5M3FNU
  %fp = arith.sitofp %x : i32 to f8E5M3FNU
  %r = arith.cmpf ogt, %fp, %zero : f8E5M3FNU
  return %r : i1
}

// E8M0 has neither a sign nor zero: converting integer zero produces its
// smallest positive value. Do not apply reasoning that assumes zero is exact.
// CHECK-LABEL: @cmpf_int_to_fp_no_zero(
// CHECK: %[[U:.*]] = arith.uitofp %arg0 : i8 to f8E8M0FNU
// CHECK: %[[UR:.*]] = arith.cmpf oeq, %[[U]], %{{.*}} : f8E8M0FNU
// CHECK: %[[S:.*]] = arith.sitofp %arg1 : i32 to f8E8M0FNU
// CHECK: %[[SR:.*]] = arith.cmpf ogt, %[[S]], %{{.*}} : f8E8M0FNU
// CHECK: return %[[UR]], %[[SR]]
func.func @cmpf_int_to_fp_no_zero(%x: i8, %y: i32) -> (i1, i1) {
  %smallest = arith.constant 0x00 : f8E8M0FNU
  %one = arith.constant 1.0 : f8E8M0FNU
  %u = arith.uitofp %x : i8 to f8E8M0FNU
  %ur = arith.cmpf oeq, %u, %smallest : f8E8M0FNU
  %s = arith.sitofp %y : i32 to f8E8M0FNU
  %sr = arith.cmpf ogt, %s, %one : f8E8M0FNU
  return %ur, %sr : i1, i1
}

// Finite-only overflow saturates. Even though i4 fits in the precision of
// f6E2M3FN, unsigned 8 and signed -8 convert to 7.5 and -7.5. Equality against
// these fractional constants is therefore not always false.
// CHECK-LABEL: @cmpf_int_to_fp_saturating_overflow(
// CHECK: %[[U:.*]] = arith.uitofp %arg0 : i4 to f6E2M3FN
// CHECK: %[[UR:.*]] = arith.cmpf oeq, %[[U]], %{{.*}} : f6E2M3FN
// CHECK: %[[S:.*]] = arith.sitofp %arg0 : i4 to f6E2M3FN
// CHECK: %[[SR:.*]] = arith.cmpf oeq, %[[S]], %{{.*}} : f6E2M3FN
// CHECK: return %[[UR]], %[[SR]]
func.func @cmpf_int_to_fp_saturating_overflow(%x: i4) -> (i1, i1) {
  %max = arith.constant 7.5 : f6E2M3FN
  %min = arith.constant -7.5 : f6E2M3FN
  %u = arith.uitofp %x : i4 to f6E2M3FN
  %ur = arith.cmpf oeq, %u, %max : f6E2M3FN
  %s = arith.sitofp %x : i4 to f6E2M3FN
  %sr = arith.cmpf oeq, %s, %min : f6E2M3FN
  return %ur, %sr : i1, i1
}

// Formats without infinities remain supported when the integer range fits
// within their exponent range, including equality at the exponent bound.
// CHECK-LABEL: @cmpf_int_to_fp_safe_nan_only(
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i9
// CHECK-DAG: %[[C2:.*]] = arith.constant 1 : i16
// CHECK: %[[R1:.*]] = arith.cmpi sgt, %arg0, %[[C1]] : i9
// CHECK: %[[R2:.*]] = arith.cmpi eq, %arg1, %[[C2]] : i16
// CHECK: return %[[R1]], %[[R2]]
func.func @cmpf_int_to_fp_safe_nan_only(%x: i9, %y: i16) -> (i1, i1) {
  %one1 = arith.constant 1.0 : f8E4M3FN
  %one2 = arith.constant 1.0 : f8E5M3FNU
  %s = arith.sitofp %x : i9 to f8E4M3FN
  %r1 = arith.cmpf ogt, %s, %one1 : f8E4M3FN
  %u = arith.uitofp %y : i16 to f8E5M3FNU
  %r2 = arith.cmpf oeq, %u, %one2 : f8E5M3FNU
  return %r1, %r2 : i1, i1
}

// CHECK-LABEL: @cmpf_int_to_fp_safe_finite_only(
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i2
// CHECK-DAG: %[[C2:.*]] = arith.constant 1 : i3
// CHECK-DAG: %[[C3:.*]] = arith.constant 1 : i4
// CHECK: %[[R1:.*]] = arith.cmpi eq, %arg0, %[[C1]] : i2
// CHECK: %[[R2:.*]] = arith.cmpi eq, %arg1, %[[C2]] : i3
// CHECK: %[[R3:.*]] = arith.cmpi ugt, %arg2, %[[C3]] : i4
// CHECK: return %[[R1]], %[[R2]], %[[R3]]
func.func @cmpf_int_to_fp_safe_finite_only(%x: i2, %y: i3, %z: i4) -> (i1, i1, i1) {
  %one1 = arith.constant 1.0 : f4E2M1FN
  %one2 = arith.constant 1.0 : f6E2M3FN
  %one3 = arith.constant 1.0 : f6E3M2FN
  %f1 = arith.uitofp %x : i2 to f4E2M1FN
  %r1 = arith.cmpf oeq, %f1, %one1 : f4E2M1FN
  %f2 = arith.sitofp %y : i3 to f6E2M3FN
  %r2 = arith.cmpf oeq, %f2, %one2 : f6E2M3FN
  %f3 = arith.uitofp %z : i4 to f6E3M2FN
  %r3 = arith.cmpf ogt, %f3, %one3 : f6E3M2FN
  return %r1, %r2, %r3 : i1, i1, i1
}

// IEEE-style FP8 formats can overflow to infinity without producing NaN or
// saturating. This comparison remains valid even for integers that overflow.
// CHECK-LABEL: @cmpf_sitofp_ieee_fp8(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK: %[[R:.*]] = arith.cmpi sle, %arg0, %[[ZERO]] : i8
// CHECK: return %[[R]]
func.func @cmpf_sitofp_ieee_fp8(%x: i8) -> i1 {
  %half = arith.constant 0.5 : f8E3M4
  %fp = arith.sitofp %x : i8 to f8E3M4
  %r = arith.cmpf olt, %fp, %half : f8E3M4
  return %r : i1
}

// Rounding guards are still needed even when overflow has IEEE semantics.
// +/-16777217 round to +/-16777216, but only 16677216 converts to 16677216.0.
// CHECK-LABEL: @cmpf_sitofp_rounding_boundary(
// CHECK: %[[C:.*]] = arith.constant 16677216 : i32
// CHECK: %[[FP:.*]] = arith.sitofp %arg0 : i32 to f32
// CHECK: %[[EXACT:.*]] = arith.cmpi eq, %arg0, %[[C]] : i32
// CHECK: %[[POS:.*]] = arith.cmpf oeq, %[[FP]], %{{.*}} : f32
// CHECK: %[[NEG:.*]] = arith.cmpf oeq, %[[FP]], %{{.*}} : f32
// CHECK: return %[[EXACT]], %[[POS]], %[[NEG]]
func.func @cmpf_sitofp_rounding_boundary(%x: i32) -> (i1, i1, i1) {
  %exact = arith.constant 16677216.0 : f32
  %pos = arith.constant 16777216.0 : f32
  %neg = arith.constant -16777216.0 : f32
  %fp = arith.sitofp %x : i32 to f32
  %r1 = arith.cmpf oeq, %fp, %exact : f32
  %r2 = arith.cmpf oeq, %fp, %pos : f32
  %r3 = arith.cmpf oeq, %fp, %neg : f32
  return %r1, %r2, %r3 : i1, i1, i1
}

// Unconditional predicates must not reach convertToIntegerPredicate, which
// only accepts predicates with an integer comparison equivalent.
// CHECK-LABEL: @cmpf_int_to_fp_always(
// CHECK-DAG: %[[TRUE:.*]] = arith.constant true
// CHECK-DAG: %[[FALSE:.*]] = arith.constant false
// CHECK: return %[[TRUE]], %[[FALSE]]
func.func @cmpf_int_to_fp_always(%x: i32) -> (i1, i1) {
  %zero = arith.constant 0.0 : f32
  %fp = arith.sitofp %x : i32 to f32
  %t = arith.cmpf true, %fp, %zero : f32
  %f = arith.cmpf false, %fp, %zero : f32
  return %t, %f : i1, i1
}

// -----

// CHECK-LABEL: @foldShl(
// CHECK: %[[res:.+]] = arith.constant 4294967296 : i64
// CHECK: return %[[res]]
func.func @foldShl() -> i64 {
  %c1 = arith.constant 1 : i64
  %c32 = arith.constant 32 : i64
  %r = arith.shli %c1, %c32 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShl(
// CHECK: %[[res:.+]] = arith.shli
// CHECK: return %[[res]]
func.func @nofoldShl() -> i64 {
  %c1 = arith.constant 1 : i64
  %c132 = arith.constant 132 : i64
  %r = arith.shli %c1, %c132 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShl2(
// CHECK: %[[res:.+]] = arith.shli
// CHECK: return %[[res]]
func.func @nofoldShl2() -> i64 {
  %c1 = arith.constant 1 : i64
  %cm32 = arith.constant -32 : i64
  %r = arith.shli %c1, %cm32 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShl3(
// CHECK: %[[res:.+]] = arith.shli
// CHECK: return %[[res]]
func.func @nofoldShl3() -> i64 {
  %c1 = arith.constant 1 : i64
  %c64 = arith.constant 64 : i64
  // Note that this should return Poison in the future.
  %r = arith.shli %c1, %c64 : i64
  return %r : i64
}

// CHECK-LABEL: @foldShru(
// CHECK: %[[res:.+]] = arith.constant 2 : i64
// CHECK: return %[[res]]
func.func @foldShru() -> i64 {
  %c1 = arith.constant 8 : i64
  %c32 = arith.constant 2 : i64
  %r = arith.shrui %c1, %c32 : i64
  return %r : i64
}

// CHECK-LABEL: @foldShru2(
// CHECK: %[[res:.+]] = arith.constant 9223372036854775807 : i64
// CHECK: return %[[res]]
func.func @foldShru2() -> i64 {
  %c1 = arith.constant -2 : i64
  %c32 = arith.constant 1 : i64
  %r = arith.shrui %c1, %c32 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShru(
// CHECK: %[[res:.+]] = arith.shrui
// CHECK: return %[[res]]
func.func @nofoldShru() -> i64 {
  %c1 = arith.constant 8 : i64
  %c132 = arith.constant 132 : i64
  %r = arith.shrui %c1, %c132 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShru2(
// CHECK: %[[res:.+]] = arith.shrui
// CHECK: return %[[res]]
func.func @nofoldShru2() -> i64 {
  %c1 = arith.constant 8 : i64
  %cm32 = arith.constant -32 : i64
  %r = arith.shrui %c1, %cm32 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShru3(
// CHECK: %[[res:.+]] = arith.shrui
// CHECK: return %[[res]]
func.func @nofoldShru3() -> i64 {
  %c1 = arith.constant 8 : i64
  %c64 = arith.constant 64 : i64
  // Note that this should return Poison in the future.
  %r = arith.shrui %c1, %c64 : i64
  return %r : i64
}

// CHECK-LABEL: @foldShrs(
// CHECK: %[[res:.+]] = arith.constant 2 : i64
// CHECK: return %[[res]]
func.func @foldShrs() -> i64 {
  %c1 = arith.constant 8 : i64
  %c32 = arith.constant 2 : i64
  %r = arith.shrsi %c1, %c32 : i64
  return %r : i64
}

// CHECK-LABEL: @foldShrs2(
// CHECK: %[[res:.+]] = arith.constant -1 : i64
// CHECK: return %[[res]]
func.func @foldShrs2() -> i64 {
  %c1 = arith.constant -2 : i64
  %c32 = arith.constant 1 : i64
  %r = arith.shrsi %c1, %c32 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShrs(
// CHECK: %[[res:.+]] = arith.shrsi
// CHECK: return %[[res]]
func.func @nofoldShrs() -> i64 {
  %c1 = arith.constant 8 : i64
  %c132 = arith.constant 132 : i64
  %r = arith.shrsi %c1, %c132 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShrs2(
// CHECK: %[[res:.+]] = arith.shrsi
// CHECK: return %[[res]]
func.func @nofoldShrs2() -> i64 {
  %c1 = arith.constant 8 : i64
  %cm32 = arith.constant -32 : i64
  %r = arith.shrsi %c1, %cm32 : i64
  return %r : i64
}

// CHECK-LABEL: @nofoldShrs3(
// CHECK: %[[res:.+]] = arith.shrsi
// CHECK: return %[[res]]
func.func @nofoldShrs3() -> i64 {
  %c1 = arith.constant 8 : i64
  %c64 = arith.constant 64 : i64
  // Note that this should return Poison in the future.
  %r = arith.shrsi %c1, %c64 : i64
  return %r : i64
}

// CHECK-LABEL: @shli_zero_lhs
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]]
func.func @shli_zero_lhs(%arg0 : i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = arith.shli %c0, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: @shrui_zero_lhs_and_self
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]], %[[C0]]
func.func @shrui_zero_lhs_and_self(%arg0 : i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %0 = arith.shrui %c0, %arg0 : i32
  %1 = arith.shrui %arg0, %arg0 : i32
  return %0, %1 : i32, i32
}

// CHECK-LABEL: @shrsi_zero_lhs_and_self
//       CHECK:   %[[C0:.+]] = arith.constant 0 : i32
//       CHECK:   return %[[C0]], %[[C0]]
func.func @shrsi_zero_lhs_and_self(%arg0 : i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %0 = arith.shrsi %c0, %arg0 : i32
  %1 = arith.shrsi %arg0, %arg0 : i32
  return %0, %1 : i32, i32
}

// CHECK-LABEL: @shrsi_all_ones_lhs
//       CHECK:   %[[CM1:.+]] = arith.constant -1 : i32
//       CHECK:   return %[[CM1]]
func.func @shrsi_all_ones_lhs(%arg0 : i32) -> i32 {
  %cm1 = arith.constant -1 : i32
  %0 = arith.shrsi %cm1, %arg0 : i32
  return %0 : i32
}

// CHECK-LABEL: @shift_self_vector
//   CHECK-DAG:   %[[C0:.+]] = arith.constant dense<0> : vector<4xi32>
//   CHECK-DAG:   %[[CM1:.+]] = arith.constant dense<-1> : vector<4xi32>
//       CHECK:   return %[[C0]], %[[C0]], %[[CM1]]
func.func @shift_self_vector(%arg0 : vector<4xi32>)
    -> (vector<4xi32>, vector<4xi32>, vector<4xi32>) {
  %cm1 = arith.constant dense<-1> : vector<4xi32>
  %0 = arith.shrui %arg0, %arg0 : vector<4xi32>
  %1 = arith.shrsi %arg0, %arg0 : vector<4xi32>
  %2 = arith.shrsi %cm1, %arg0 : vector<4xi32>
  return %0, %1, %2 : vector<4xi32>, vector<4xi32>, vector<4xi32>
}

// A dynamic shape must bail out of the x>>x constant fold.
// CHECK-LABEL: @shr_self_dynamic_no_fold
//       CHECK:   arith.shrui
//       CHECK:   arith.shrsi
func.func @shr_self_dynamic_no_fold(%arg0 : tensor<?xi32>)
    -> (tensor<?xi32>, tensor<?xi32>) {
  %0 = arith.shrui %arg0, %arg0 : tensor<?xi32>
  %1 = arith.shrsi %arg0, %arg0 : tensor<?xi32>
  return %0, %1 : tensor<?xi32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: @test_negf(
// CHECK: %[[res:.+]] = arith.constant -2.0
// CHECK: return %[[res]]
func.func @test_negf() -> (f32) {
  %c = arith.constant 2.0 : f32
  %0 = arith.negf %c : f32
  return %0: f32
}

// CHECK-LABEL: @test_negf1(
// CHECK-SAME: %[[arg0:.+]]:
// CHECK: return %[[arg0]]
func.func @test_negf1(%f : f32) -> (f32) {
  %0 = arith.negf %f : f32
  %1 = arith.negf %0 : f32
  return %1: f32
}

// -----

// CHECK-LABEL: @test_flush_denormals_const(
// CHECK: %[[res:.+]] = arith.constant 0.000000e+00 : f32
// CHECK: return %[[res]]
func.func @test_flush_denormals_const() -> (f32) {
  %c = arith.constant 1.0e-40 : f32
  %0 = arith.flush_denormals %c : f32
  return %0 : f32
}

// -----

// CHECK-LABEL: @test_flush_denormals_idempotent(
// CHECK-SAME: %[[arg0:.+]]:
// CHECK: %[[res:.+]] = arith.flush_denormals %[[arg0]] : f32
// CHECK: return %[[res]]
func.func @test_flush_denormals_idempotent(%f : f32) -> (f32) {
  %0 = arith.flush_denormals %f : f32
  %1 = arith.flush_denormals %0 : f32
  return %1 : f32
}

// -----

// CHECK-LABEL: @test_remui(
// CHECK: %[[res:.+]] = arith.constant dense<[0, 0, 4, 2]> : vector<4xi32>
// CHECK: return %[[res]]
func.func @test_remui() -> (vector<4xi32>) {
  %v1 = arith.constant dense<[9, 9, 9, 9]> : vector<4xi32>
  %v2 = arith.constant dense<[1, 3, 5, 7]> : vector<4xi32>
  %0 = arith.remui %v1, %v2 : vector<4xi32>
  return %0 : vector<4xi32>
}

// // -----

// CHECK-LABEL: @test_remui_1(
// CHECK: %[[res:.+]] = arith.constant dense<0> : vector<4xi32>
// CHECK: return %[[res]]
func.func @test_remui_1(%arg : vector<4xi32>) -> (vector<4xi32>) {
  %v = arith.constant dense<[1, 1, 1, 1]> : vector<4xi32>
  %0 = arith.remui %arg, %v : vector<4xi32>
  return %0 : vector<4xi32>
}

// -----

// CHECK-LABEL: @test_remsi(
// CHECK: %[[res:.+]] = arith.constant dense<[0, 0, 4, 2]> : vector<4xi32>
// CHECK: return %[[res]]
func.func @test_remsi() -> (vector<4xi32>) {
  %v1 = arith.constant dense<[9, 9, 9, 9]> : vector<4xi32>
  %v2 = arith.constant dense<[1, 3, 5, 7]> : vector<4xi32>
  %0 = arith.remsi %v1, %v2 : vector<4xi32>
  return %0 : vector<4xi32>
}

// // -----

// CHECK-LABEL: @test_remsi_1(
// CHECK: %[[res:.+]] = arith.constant dense<0> : vector<4xi32>
// CHECK: return %[[res]]
func.func @test_remsi_1(%arg : vector<4xi32>) -> (vector<4xi32>) {
  %v = arith.constant dense<[1, 1, 1, 1]> : vector<4xi32>
  %0 = arith.remsi %arg, %v : vector<4xi32>
  return %0 : vector<4xi32>
}

// -----

// CHECK-LABEL: @test_remf(
// CHECK: %[[res:.+]] = arith.constant 1.000000e+00 : f32
// CHECK: return %[[res]]
func.func @test_remf() -> (f32) {
  %v1 = arith.constant 3.0 : f32
  %v2 = arith.constant 2.0 : f32
  %0 = arith.remf %v1, %v2 : f32
  return %0 : f32
}

// CHECK-LABEL: @test_remf2(
// CHECK: %[[respos:.+]] = arith.constant 1.000000e+00 : f32
// CHECK: %[[resneg:.+]] = arith.constant -1.000000e+00 : f32
// CHECK: return %[[respos]], %[[resneg]]
func.func @test_remf2() -> (f32, f32) {
  %v1 = arith.constant 3.0 : f32
  %v2 = arith.constant -2.0 : f32
  %v3 = arith.constant -3.0 : f32
  %0 = arith.remf %v1, %v2 : f32
  %1 = arith.remf %v3, %v2 : f32
  return %0, %1 : f32, f32
}

// CHECK-LABEL: @test_remf_vec(
// CHECK: %[[res:.+]] = arith.constant dense<[1.000000e+00, 0.000000e+00, -1.000000e+00, 0.000000e+00]> : vector<4xf32>
// CHECK: return %[[res]]
func.func @test_remf_vec() -> (vector<4xf32>) {
  %v1 = arith.constant dense<[1.0, 2.0, -3.0, 4.0]> : vector<4xf32>
  %v2 = arith.constant dense<[2.0, 2.0, 2.0, 2.0]> : vector<4xf32>
  %0 = arith.remf %v1, %v2 : vector<4xf32>
  return %0 : vector<4xf32>
}

// -----

// CHECK-LABEL: @test_andi_not_fold_rhs(
// CHECK-SAME: %[[ARG0:[[:alnum:]]+]]
// CHECK: %[[C:.*]] = arith.constant 0 : index
// CHECK: return %[[C]]

func.func @test_andi_not_fold_rhs(%arg0 : index) -> index {
    %0 = arith.constant -1 : index
    %1 = arith.xori %arg0, %0 : index
    %2 = arith.andi %arg0, %1 : index
    return %2 : index
}


// CHECK-LABEL: @test_andi_not_fold_lhs(
// CHECK-SAME: %[[ARG0:[[:alnum:]]+]]
// CHECK: %[[C:.*]] = arith.constant 0 : index
// CHECK: return %[[C]]

func.func @test_andi_not_fold_lhs(%arg0 : index) -> index {
    %0 = arith.constant -1 : index
    %1 = arith.xori %arg0, %0 : index
    %2 = arith.andi %1, %arg0 : index
    return %2 : index
}

// -----

// CHECK-LABEL: @test_andi_not_fold_rhs_vec(
// CHECK-SAME: %[[ARG0:[[:alnum:]]+]]
// CHECK: %[[C:.*]] = arith.constant dense<0> : vector<2xi32>
// CHECK: return %[[C]]

func.func @test_andi_not_fold_rhs_vec(%arg0 : vector<2xi32>) -> vector<2xi32> {
    %0 = arith.constant dense<[-1, -1]> : vector<2xi32>
    %1 = arith.xori %arg0, %0 : vector<2xi32>
    %2 = arith.andi %arg0, %1 : vector<2xi32>
    return %2 : vector<2xi32>
}


// CHECK-LABEL: @test_andi_not_fold_lhs_vec(
// CHECK-SAME: %[[ARG0:[[:alnum:]]+]]
// CHECK: %[[C:.*]] = arith.constant dense<0> : vector<2xi32>
// CHECK: return %[[C]]

func.func @test_andi_not_fold_lhs_vec(%arg0 : vector<2xi32>) -> vector<2xi32> {
    %0 = arith.constant dense<[-1, -1]> : vector<2xi32>
    %1 = arith.xori %arg0, %0 : vector<2xi32>
    %2 = arith.andi %1, %arg0 : vector<2xi32>
    return %2 : vector<2xi32>
}

// -----
/// xor(xor(x, a), a) -> x

// CHECK-LABEL: @xorxor0(
//       CHECK-NOT: xori
//       CHECK:   return %arg0
func.func @xorxor0(%a : i32, %b : i32) -> i32 {
  %c = arith.xori %a, %b : i32
  %res = arith.xori %c, %b : i32
  return %res : i32
}

// -----
/// xor(xor(a, x), a) -> x

// CHECK-LABEL: @xorxor1(
//       CHECK-NOT: xori
//       CHECK:   return %arg0
func.func @xorxor1(%a : i32, %b : i32) -> i32 {
  %c = arith.xori %b, %a : i32
  %res = arith.xori %c, %b : i32
  return %res : i32
}

// -----
/// xor(a, xor(x, a)) -> x

// CHECK-LABEL: @xorxor2(
//       CHECK-NOT: xori
//       CHECK:   return %arg0
func.func @xorxor2(%a : i32, %b : i32) -> i32 {
  %c = arith.xori %a, %b : i32
  %res = arith.xori %b, %c : i32
  return %res : i32
}

// -----
/// xor(a, xor(a, x)) -> x

// CHECK-LABEL: @xorxor3(
//       CHECK-NOT: xori
//       CHECK:   return %arg0
func.func @xorxor3(%a : i32, %b : i32) -> i32 {
  %c = arith.xori %b, %a : i32
  %res = arith.xori %b, %c : i32
  return %res : i32
}

// -----

/// and(a, and(a, b)) -> and(a, b)

// CHECK-LABEL: @andand0
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.andi %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @andand0(%a : i32, %b : i32) -> i32 {
  %c = arith.andi %a, %b : i32
  %res = arith.andi %a, %c : i32
  return %res : i32
}

// CHECK-LABEL: @andand1
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.andi %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @andand1(%a : i32, %b : i32) -> i32 {
  %c = arith.andi %a, %b : i32
  %res = arith.andi %c, %a : i32
  return %res : i32
}

// CHECK-LABEL: @andand2
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.andi %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @andand2(%a : i32, %b : i32) -> i32 {
  %c = arith.andi %a, %b : i32
  %res = arith.andi %b, %c : i32
  return %res : i32
}

// CHECK-LABEL: @andand3
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.andi %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @andand3(%a : i32, %b : i32) -> i32 {
  %c = arith.andi %a, %b : i32
  %res = arith.andi %c, %b : i32
  return %res : i32
}

// -----

/// or(a, or(a, b)) -> or(a, b)

// CHECK-LABEL: @oror0
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.ori %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @oror0(%a : i32, %b : i32) -> i32 {
  %c = arith.ori %a, %b : i32
  %res = arith.ori %a, %c : i32
  return %res : i32
}

// CHECK-LABEL: @oror1
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.ori %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @oror1(%a : i32, %b : i32) -> i32 {
  %c = arith.ori %a, %b : i32
  %res = arith.ori %c, %a : i32
  return %res : i32
}

// CHECK-LABEL: @oror2
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.ori %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @oror2(%a : i32, %b : i32) -> i32 {
  %c = arith.ori %a, %b : i32
  %res = arith.ori %b, %c : i32
  return %res : i32
}

// CHECK-LABEL: @oror3
//  CHECK-SAME:   (%[[A:.*]]: i32, %[[B:.*]]: i32)
//       CHECK:   %[[RES:.*]] = arith.ori %[[A]], %[[B]] : i32
//       CHECK:   return %[[RES]]
func.func @oror3(%a : i32, %b : i32) -> i32 {
  %c = arith.ori %a, %b : i32
  %res = arith.ori %c, %b : i32
  return %res : i32
}

// CHECK-LABEL: @oror_vector
//  CHECK-SAME:   (%[[A:.*]]: vector<4xi32>, %[[B:.*]]: vector<4xi32>)
//       CHECK:   %[[RES:.*]] = arith.ori %[[A]], %[[B]] : vector<4xi32>
//       CHECK:   return %[[RES]]
func.func @oror_vector(%a : vector<4xi32>, %b : vector<4xi32>) -> vector<4xi32> {
  %c = arith.ori %a, %b : vector<4xi32>
  %res = arith.ori %c, %a : vector<4xi32>
  return %res : vector<4xi32>
}

// -----

// CHECK-LABEL: @truncIShrSIToTrunciShrUI
//  CHECK-SAME:   (%[[A:.+]]: i64)
//  CHECK-NEXT:   %[[C32:.+]] = arith.constant 32 : i64
//  CHECK-NEXT:   %[[SHR:.+]] = arith.shrui %[[A]], %[[C32]] : i64
//  CHECK-NEXT:   %[[TRU:.+]] = arith.trunci %[[SHR]] : i64 to i32
//  CHECK-NEXT:   return %[[TRU]] : i32
func.func @truncIShrSIToTrunciShrUI(%a: i64) -> i32 {
  %c32 = arith.constant 32: i64
  %sh = arith.shrsi %a, %c32 : i64
  %hi = arith.trunci %sh: i64 to i32
  return %hi : i32
}

// CHECK-LABEL: @truncIShrSIExactToTrunciShrUIExact
//  CHECK-SAME:   (%[[A:.+]]: i64)
//  CHECK-NEXT:   %[[C32:.+]] = arith.constant 32 : i64
//  CHECK-NEXT:   %[[SHR:.+]] = arith.shrui %[[A]], %[[C32]] exact : i64
//  CHECK-NEXT:   %[[TRU:.+]] = arith.trunci %[[SHR]] : i64 to i32
//  CHECK-NEXT:   return %[[TRU]] : i32
func.func @truncIShrSIExactToTrunciShrUIExact(%a: i64) -> i32 {
  %c32 = arith.constant 32: i64
  %sh = arith.shrsi %a, %c32 exact : i64
  %hi = arith.trunci %sh: i64 to i32
  return %hi : i32
}

// For %a = -256, the arithmetic shift produces -1, which fits in signed i8.
// The logical shift produces 255, so retaining nsw would introduce poison.
// CHECK-LABEL: @truncIShrSIToTrunciShrUI_nsw(
//  CHECK-SAME:   %[[A:.+]]: i16
//  CHECK-NEXT:   %[[C8:.+]] = arith.constant 8 : i16
//  CHECK-NEXT:   %[[SHR:.+]] = arith.shrui %[[A]], %[[C8]] : i16
//  CHECK-NEXT:   %[[TRU:.+]] = arith.trunci %[[SHR]] : i16 to i8
//  CHECK-NEXT:   return %[[TRU]] : i8
func.func @truncIShrSIToTrunciShrUI_nsw(%a: i16) -> i8 {
  %c8 = arith.constant 8 : i16
  %sh = arith.shrsi %a, %c8 : i16
  %hi = arith.trunci %sh overflow<nsw> : i16 to i8
  return %hi : i8
}

// CHECK-LABEL: @truncIShrSIToTrunciShrUI_nuw(
//  CHECK-SAME:   %[[A:.+]]: i16
//  CHECK-NEXT:   %[[C8:.+]] = arith.constant 8 : i16
//  CHECK-NEXT:   %[[SHR:.+]] = arith.shrui %[[A]], %[[C8]] : i16
//  CHECK-NEXT:   %[[TRU:.+]] = arith.trunci %[[SHR]] overflow<nuw> : i16 to i8
//  CHECK-NEXT:   return %[[TRU]] : i8
func.func @truncIShrSIToTrunciShrUI_nuw(%a: i16) -> i8 {
  %c8 = arith.constant 8 : i16
  %sh = arith.shrsi %a, %c8 : i16
  %hi = arith.trunci %sh overflow<nuw> : i16 to i8
  return %hi : i8
}

// CHECK-LABEL: @truncIShrSIToTrunciShrUI_exact_nsw_nuw(
//  CHECK-SAME:   %[[A:.+]]: i16
//  CHECK-NEXT:   %[[C8:.+]] = arith.constant 8 : i16
//  CHECK-NEXT:   %[[SHR:.+]] = arith.shrui %[[A]], %[[C8]] exact : i16
//  CHECK-NEXT:   %[[TRU:.+]] = arith.trunci %[[SHR]] overflow<nuw> : i16 to i8
//  CHECK-NEXT:   return %[[TRU]] : i8
func.func @truncIShrSIToTrunciShrUI_exact_nsw_nuw(%a: i16) -> i8 {
  %c8 = arith.constant 8 : i16
  %sh = arith.shrsi %a, %c8 exact : i16
  %hi = arith.trunci %sh overflow<nsw, nuw> : i16 to i8
  return %hi : i8
}

// CHECK-LABEL: @truncIShrSIToTrunciShrUI_nsw_vector(
//  CHECK-SAME:   %[[A:.+]]: vector<2xi16>
//  CHECK-NEXT:   %[[C8:.+]] = arith.constant dense<8> : vector<2xi16>
//  CHECK-NEXT:   %[[SHR:.+]] = arith.shrui %[[A]], %[[C8]] : vector<2xi16>
//  CHECK-NEXT:   %[[TRU:.+]] = arith.trunci %[[SHR]] : vector<2xi16> to vector<2xi8>
//  CHECK-NEXT:   return %[[TRU]] : vector<2xi8>
func.func @truncIShrSIToTrunciShrUI_nsw_vector(%a: vector<2xi16>) -> vector<2xi8> {
  %c8 = arith.constant dense<8> : vector<2xi16>
  %sh = arith.shrsi %a, %c8 : vector<2xi16>
  %hi = arith.trunci %sh overflow<nsw> : vector<2xi16> to vector<2xi8>
  return %hi : vector<2xi8>
}

// CHECK-LABEL: @truncIShrSIToTrunciShrUIBadShiftAmt1
//       CHECK:   arith.shrsi
func.func @truncIShrSIToTrunciShrUIBadShiftAmt1(%a: i64) -> i32 {
  %c33 = arith.constant 33: i64
  %sh = arith.shrsi %a, %c33 : i64
  %hi = arith.trunci %sh: i64 to i32
  return %hi : i32
}

// CHECK-LABEL: @truncIShrSIToTrunciShrUIBadShiftAmt2
//  CHECK:        arith.shrsi
func.func @truncIShrSIToTrunciShrUIBadShiftAmt2(%a: i64) -> i32 {
  %c31 = arith.constant 31: i64
  %sh = arith.shrsi %a, %c31 : i64
  %hi = arith.trunci %sh: i64 to i32
  return %hi : i32
}

// CHECK-LABEL: @foldShli0
// CHECK-SAME: (%[[ARG:.*]]: i64)
//       CHECK:   return %[[ARG]] : i64
func.func @foldShli0(%x : i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %r = arith.shli %x, %c0 : i64
  return %r : i64
}

// CHECK-LABEL: @foldShrui0
// CHECK-SAME: (%[[ARG:.*]]: i64)
//       CHECK:   return %[[ARG]] : i64
func.func @foldShrui0(%x : i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %r = arith.shrui %x, %c0 : i64
  return %r : i64
}

// CHECK-LABEL: @foldShrsi0
// CHECK-SAME: (%[[ARG:.*]]: i64)
//       CHECK:   return %[[ARG]] : i64
func.func @foldShrsi0(%x : i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %r = arith.shrsi %x, %c0 : i64
  return %r : i64
}

// CHECK-LABEL: @foldOrXor1
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK:   %[[ONE:.*]] = arith.constant true
//       CHECK:   return %[[ONE]]
func.func @foldOrXor1(%arg0: i1) -> i1 {
  %0 = arith.constant true
  %1 = arith.xori %arg0, %0 : i1
  %2 = arith.ori %arg0, %1 : i1
  return %2 : i1
}

// CHECK-LABEL: @foldOrXor2
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK:   %[[ONE:.*]] = arith.constant true
//       CHECK:   return %[[ONE]]
func.func @foldOrXor2(%arg0: i1) -> i1 {
  %0 = arith.constant true
  %1 = arith.xori %0, %arg0 : i1
  %2 = arith.ori %arg0, %1 : i1
  return %2 : i1
}

// CHECK-LABEL: @foldOrXor3
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK:   %[[ONE:.*]] = arith.constant true
//       CHECK:   return %[[ONE]]
func.func @foldOrXor3(%arg0: i1) -> i1 {
  %0 = arith.constant true
  %1 = arith.xori %arg0, %0 : i1
  %2 = arith.ori %1, %arg0 : i1
  return %2 : i1
}

// CHECK-LABEL: @foldOrXor4
//  CHECK-SAME: (%[[ARG:.*]]: i1)
//       CHECK:   %[[ONE:.*]] = arith.constant true
//       CHECK:   return %[[ONE]]
func.func @foldOrXor4(%arg0: i1) -> i1 {
  %0 = arith.constant true
  %1 = arith.xori %0, %arg0 : i1
  %2 = arith.ori %1, %arg0 : i1
  return %2 : i1
}

// CHECK-LABEL: @foldOrXor5
//  CHECK-SAME: (%[[ARG:.*]]: i32)
//       CHECK:   %[[ONE:.*]] = arith.constant -1
//       CHECK:   return %[[ONE]]
func.func @foldOrXor5(%arg0: i32) -> i32 {
  %0 = arith.constant -1 : i32
  %1 = arith.xori %arg0, %0 : i32
  %2 = arith.ori %arg0, %1 : i32
  return %2 : i32
}

// CHECK-LABEL: @foldOrXor6
//  CHECK-SAME: (%[[ARG:.*]]: index)
//       CHECK:   %[[ONE:.*]] = arith.constant -1
//       CHECK:   return %[[ONE]]
func.func @foldOrXor6(%arg0: index) -> index {
  %0 = arith.constant -1 : index
  %1 = arith.xori %arg0, %0 : index
  %2 = arith.ori %arg0, %1 : index
  return %2 : index
}

// CHECK-LABEL: @selectOfPoison
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]: i32
// CHECK: %[[UB:.*]] = ub.poison : i32
// CHECK: return %[[ARG]], %[[ARG]], %[[UB]], %[[ARG]]
func.func @selectOfPoison(%cond : i1, %arg: i32) -> (i32, i32, i32, i32) {
  %poison = ub.poison : i32
  %select1 = arith.select %cond, %poison, %arg : i32
  %select2 = arith.select %cond, %arg, %poison : i32

  // Check that constant folding is applied prior to poison handling.
  %true = arith.constant true
  %false = arith.constant false
  %select3 = arith.select %true, %poison, %arg : i32
  %select4 = arith.select %false, %poison, %arg : i32
  return %select1, %select2, %select3, %select4 : i32, i32, i32, i32
}

// CHECK-LABEL: @addi_poison1
//       CHECK:   %[[P:.*]] = ub.poison : i32
//       CHECK:   return %[[P]]
func.func @addi_poison1(%arg: i32) -> i32 {
  %0 = ub.poison : i32
  %1 = arith.addi %0, %arg : i32
  return %1 : i32
}

// CHECK-LABEL: @addi_poison2
//       CHECK:   %[[P:.*]] = ub.poison : i32
//       CHECK:   return %[[P]]
func.func @addi_poison2(%arg: i32) -> i32 {
  %0 = ub.poison : i32
  %1 = arith.addi %arg, %0 : i32
  return %1 : i32
}

// CHECK-LABEL: @addf_poison1
//       CHECK:   %[[P:.*]] = ub.poison : f32
//       CHECK:   return %[[P]]
func.func @addf_poison1(%arg: f32) -> f32 {
  %0 = ub.poison : f32
  %1 = arith.addf %0, %arg : f32
  return %1 : f32
}

// CHECK-LABEL: @addf_poison2
//       CHECK:   %[[P:.*]] = ub.poison : f32
//       CHECK:   return %[[P]]
func.func @addf_poison2(%arg: f32) -> f32 {
  %0 = ub.poison : f32
  %1 = arith.addf %arg, %0 : f32
  return %1 : f32
}


// CHECK-LABEL: @negf_poison
//       CHECK:   %[[P:.*]] = ub.poison : f32
//       CHECK:   return %[[P]]
func.func @negf_poison() -> f32 {
  %0 = ub.poison : f32
  %1 = arith.negf %0 : f32
  return %1 : f32
}

// CHECK-LABEL: @extsi_poison
//       CHECK:   %[[P:.*]] = ub.poison : i64
//       CHECK:   return %[[P]]
func.func @extsi_poison() -> i64 {
  %0 = ub.poison : i32
  %1 = arith.extsi %0 : i32 to i64
  return %1 : i64
}

// Just checks that this doesn't crash.
// CHECK-LABEL: @unsignedExtendConstantResource
func.func @unsignedExtendConstantResource() -> tensor<i16> {
  %c2 = arith.constant dense_resource<blob1> : tensor<i8>
  %ext = arith.extui %c2 : tensor<i8> to tensor<i16>
  return %ext : tensor<i16>
}

// CHECK-LABEL: @sequences_fastmath_contract
// CHECK-SAME: ([[ARG0:%.+]]: bf16)
// CHECK: [[EXTF:%.+]] = arith.extf [[ARG0]]
// CHECK: [[ABSF:%.+]] = math.absf [[EXTF]]
// CHECK: [[SIN:%.+]] = math.sin [[ABSF]]
// CHECK: [[TRUNCF:%.+]] = arith.truncf [[SIN]]
// CHECK: return [[TRUNCF]] : bf16
func.func @sequences_fastmath_contract(%arg0: bf16) -> bf16 {
  %0 = arith.extf %arg0 fastmath<contract> : bf16 to f32
  %1 = math.absf %0 : f32
  %2 = arith.truncf %1 fastmath<contract> : f32 to bf16
  %3 = arith.extf %2 fastmath<contract> : bf16 to f32
  %4 = math.sin %3 : f32
  %5 = arith.truncf %4 fastmath<contract> : f32 to bf16
  return %5 : bf16
}

// CHECK-LABEL: @sequences_no_fastmath
// CHECK-SAME: ([[ARG0:%.+]]: bf16)
// CHECK: [[EXTF:%.+]] = arith.extf [[ARG0]]
// CHECK: [[ABSF:%.+]] = math.absf [[EXTF]]
// CHECK: [[TRUNCF1:%.+]] = arith.truncf [[ABSF]]
// CHECK: [[EXTF1:%.+]] = arith.extf [[TRUNCF1]]
// CHECK: [[SIN:%.+]] = math.sin [[EXTF1]]
// CHECK: [[TRUNCF:%.+]] = arith.truncf [[SIN]]
// CHECK: return [[TRUNCF]] : bf16
func.func @sequences_no_fastmath(%arg0: bf16) -> bf16 {
  %0 = arith.extf %arg0 : bf16 to f32
  %1 = math.absf %0 : f32
  %2 = arith.truncf %1 : f32 to bf16
  %3 = arith.extf %2 : bf16 to f32
  %4 = math.sin %3 : f32
  %5 = arith.truncf %4 : f32 to bf16
  return %5 : bf16
}

// CHECK-LABEL: @eliminate_cast_to_f16
// CHECK: return [[arg0:%.+]] : f32
func.func @eliminate_cast_to_f16(%arg0: f32) -> f32 {
  %0 = arith.truncf %arg0 fastmath<contract> : f32 to f16
  %1 = arith.extf %0 fastmath<contract> : f16 to f32
  return %1 : f32
}

// CHECK-LABEL: @eliminate_cast_to_bf16
// CHECK: return [[arg0:%.+]] : f32
func.func @eliminate_cast_to_bf16(%arg0: f32) -> f32 {
  %0 = arith.truncf %arg0 fastmath<contract> : f32 to bf16
  %1 = arith.extf %0 fastmath<contract> : bf16 to f32
  return %1 : f32
}

// CHECK-LABEL: @bf16_sin_vector
// CHECK-SAME: ([[ARG0:%.+]]: vector<32x32x32xbf16>)
// CHECK: [[EXTF:%.+]] = arith.extf [[ARG0]]
// CHECK: [[ABSF:%.+]] = math.absf [[EXTF]]
// CHECK: [[SIN:%.+]] = math.sin [[ABSF]]
// CHECK: [[TRUNCF:%.+]] = arith.truncf [[SIN]]
// CHECK: return [[TRUNCF]] : vector<32x32x32xbf16>
func.func @bf16_sin_vector(%arg0: vector<32x32x32xbf16>) -> vector<32x32x32xbf16> {
  %0 = arith.extf %arg0 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %1 = math.absf %0 : vector<32x32x32xf32>
  %2 = arith.truncf %1 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  %3 = arith.extf %2 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %4 = math.sin %3 : vector<32x32x32xf32>
  %5 = arith.truncf %4 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  return %5 : vector<32x32x32xbf16>
}

// CHECK-LABEL: @f16_sin_vector
// CHECK-SAME: ([[ARG0:%.+]]: vector<32x32x32xf16>)
// CHECK: [[EXTF:%.+]] = arith.extf [[ARG0]]
// CHECK: [[ABSF:%.+]] = math.absf [[EXTF]]
// CHECK: [[SIN:%.+]] = math.sin [[ABSF]]
// CHECK: [[TRUNCF:%.+]] = arith.truncf [[SIN]]
// CHECK: return [[TRUNCF]] : vector<32x32x32xf16>
func.func @f16_sin_vector(%arg0: vector<32x32x32xf16>) -> vector<32x32x32xf16> {
  %0 = arith.extf %arg0 fastmath<contract> : vector<32x32x32xf16> to vector<32x32x32xf32>
  %1 = math.absf %0 : vector<32x32x32xf32>
  %2 = arith.truncf %1 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xf16>
  %3 = arith.extf %2 fastmath<contract> : vector<32x32x32xf16> to vector<32x32x32xf32>
  %4 = math.sin %3 : vector<32x32x32xf32>
  %5 = arith.truncf %4 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xf16>
  return %5 : vector<32x32x32xf16>
}

// CHECK-LABEL: @bf16_branch_vector
// CHECK-SAME: ([[ARG0:%.+]]: vector<32x32x32xbf16>)
// CHECK: [[EXTF:%.+]] = arith.extf [[ARG0]]
// CHECK: [[ABSF:%.+]] = math.absf [[EXTF]]
// CHECK-DAG: [[SIN:%.+]] = math.sin [[ABSF]]
// CHECK-DAG: [[COS:%.+]] = math.cos [[ABSF]]
// CHECK: [[ADDF:%.+]] = arith.addf [[SIN]], [[COS]]
// CHECK: [[TRUNCF:%.+]] = arith.truncf [[ADDF]]
// CHECK: return [[TRUNCF]] : vector<32x32x32xbf16>
func.func @bf16_branch_vector(%arg0: vector<32x32x32xbf16>) -> vector<32x32x32xbf16> {
  %0 = arith.extf %arg0 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %1 = math.absf %0 : vector<32x32x32xf32>
  %2 = arith.truncf %1 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  %3 = arith.extf %2 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %4 = math.sin %3 : vector<32x32x32xf32>
  %5 = arith.truncf %4 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  %6 = arith.extf %5 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %7 = math.cos %3 : vector<32x32x32xf32>
  %8 = arith.truncf %7 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  %9 = arith.extf %8 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %10 = arith.addf %6, %9 : vector<32x32x32xf32>
  %11 = arith.truncf %10 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  return %11 : vector<32x32x32xbf16>
}

// CHECK-LABEL: @bf16_fma
// CHECK-SAME: ([[ARG0:%.+]]: vector<32x32x32xbf16>, [[ARG1:%.+]]: vector<32x32x32xbf16>, [[ARG2:%.+]]: vector<32x32x32xbf16>)
// CHECK: [[EXTF0:%.+]] = arith.extf [[ARG0]]
// CHECK: [[ABSF:%.+]] = math.absf [[EXTF0]]
// CHECK-DAG: [[SIN:%.+]] = math.sin [[ABSF]]
// CHECK: [[TRUNCF0:%.+]] = arith.truncf [[SIN]]
// CHECK-DAG: [[FMA:%.+]] = math.fma [[TRUNCF0]], [[ARG1]], [[ARG2]]
// CHECK: [[EXTF1:%.+]] = arith.extf [[FMA]]
// CHECK: [[ADDF:%.+]] = arith.addf [[EXTF1]], [[SIN]]
// CHECK: [[TRUNCF1:%.+]] = arith.truncf [[ADDF]]
// CHECK: return [[TRUNCF1]] : vector<32x32x32xbf16>
func.func @bf16_fma(%arg0: vector<32x32x32xbf16>, %arg1: vector<32x32x32xbf16>, %arg2: vector<32x32x32xbf16>) -> vector<32x32x32xbf16> {
  %0 = arith.extf %arg0 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %1 = math.absf %0 : vector<32x32x32xf32>
  %2 = arith.truncf %1 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  %3 = arith.extf %2 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %4 = math.sin %3 : vector<32x32x32xf32>
  %5 = arith.truncf %4 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  %6 = arith.extf %5 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %7 = math.fma %5, %arg1, %arg2 : vector<32x32x32xbf16>
  %8 = arith.extf %7 fastmath<contract> : vector<32x32x32xbf16> to vector<32x32x32xf32>
  %9 = arith.addf %8, %6 : vector<32x32x32xf32>
  %10 = arith.truncf %9 fastmath<contract> : vector<32x32x32xf32> to vector<32x32x32xbf16>
  return %10 : vector<32x32x32xbf16>
}

{-#
  dialect_resources: {
    builtin: {
      // Note: This is just copied blob, the actual value isn't used or checked.
      blob1: "0x08000000010000000000000002000000000000000300000000000000"
    }
  }
#-}

// CHECK-LABEL: func @unreachable()
// CHECK-NEXT: return
// CHECK-NOT: arith
func.func @unreachable() {
  return
^unreachable:
  %c1_i64 = arith.constant 1 : i64
  // This self referencing operation is legal in an unreachable block.
  // Many patterns are unsafe with respect to this kind of situation,
  // check that we don't infinite loop here.
  %add = arith.addi %add, %c1_i64 : i64
  cf.br ^unreachable
}

// -----

// Verify that cmpi with dynamic-shaped tensors does not crash during folding.
// The fold cannot create a DenseElementsAttr for dynamic shapes.
// CHECK-LABEL: @cmpi_dynamic_shape_no_fold
//       CHECK:   arith.cmpi eq
func.func @cmpi_dynamic_shape_no_fold(%arg0: tensor<?xi32>) -> tensor<?xi1> {
  %0 = arith.cmpi eq, %arg0, %arg0 : tensor<?xi32>
  return %0 : tensor<?xi1>
}

// -----

// arith.truncf of infinity to a FiniteOnly float type (f4E2M1FN) must not fold,
// since the type has no infinity representation. Previously this would crash
// inside APFloat::convert with llvm_unreachable("semantics don't support inf!").

// CHECK-LABEL: @truncf_inf_to_finite_only_no_fold
//       CHECK:   arith.truncf
func.func @truncf_inf_to_finite_only_no_fold() -> f4E2M1FN {
  %inf = arith.constant 0x7F800000 : f32
  %result = arith.truncf %inf : f32 to f4E2M1FN
  return %result : f4E2M1FN
}

// -----

// arith.truncf of negative infinity to a FiniteOnly float type must not fold.

// CHECK-LABEL: @truncf_neg_inf_to_finite_only_no_fold
//       CHECK:   arith.truncf
func.func @truncf_neg_inf_to_finite_only_no_fold() -> f4E2M1FN {
  %neg_inf = arith.constant 0xFF800000 : f32
  %result = arith.truncf %neg_inf : f32 to f4E2M1FN
  return %result : f4E2M1FN
}

// -----

// CHECK-LABEL: @convertf_fold_f8
//       CHECK:   %[[C:.*]] = arith.constant 2.000000e+00 : f8E5M2
//       CHECK:   return %[[C]]
func.func @convertf_fold_f8() -> f8E5M2 {
  %c = arith.constant 2.0 : f8E4M3FN
  %result = arith.convertf %c : f8E4M3FN to f8E5M2
  return %result : f8E5M2
}


// -----

// Self-identity folds and patterns must not build a constant of a dynamic
// shape (which would assert); they must leave the op unfolded.
// CHECK-LABEL: func @xori_self_dynamic
//       CHECK:   arith.xori
func.func @xori_self_dynamic(%arg0 : tensor<?xi32>) -> tensor<?xi32> {
  %0 = arith.xori %arg0, %arg0 : tensor<?xi32>
  return %0 : tensor<?xi32>
}

// -----

// CHECK-LABEL: func @subui_extended_self_dynamic
//       CHECK:   arith.subui_extended
func.func @subui_extended_self_dynamic(%arg0 : tensor<?xi32>)
    -> (tensor<?xi32>, tensor<?xi1>) {
  %low, %bo = arith.subui_extended %arg0, %arg0
      : tensor<?xi32>, tensor<?xi1>
  return %low, %bo : tensor<?xi32>, tensor<?xi1>
}

// -----

// CHECK-LABEL: func @subi_subi_lhs_rhs_lhs_dynamic
//       CHECK:   arith.subi
//       CHECK:   arith.subi
func.func @subi_subi_lhs_rhs_lhs_dynamic(%a : tensor<?xi32>, %b : tensor<?xi32>)
    -> tensor<?xi32> {
  %0 = arith.subi %a, %b : tensor<?xi32>
  %1 = arith.subi %0, %a : tensor<?xi32>
  return %1 : tensor<?xi32>
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_operand_orders
// CHECK-NEXT: return %arg0, %arg0, %arg0, %arg0
func.func @recompose_signed_dividend_operand_orders(%x: i32, %d: i32) -> (i32, i32, i32, i32) {
  %q = arith.divsi %x, %d : i32
  %r = arith.remsi %x, %d : i32
  %qd = arith.muli %q, %d : i32
  %dq = arith.muli %d, %q : i32
  %sum0 = arith.addi %qd, %r : i32
  %sum1 = arith.addi %dq, %r : i32
  %sum2 = arith.addi %r, %qd : i32
  %sum3 = arith.addi %r, %dq : i32
  return %sum0, %sum1, %sum2, %sum3 : i32, i32, i32, i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_index
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_index(%x: index, %d: index) -> index {
  %q = arith.divsi %x, %d : index
  %m = arith.muli %q, %d : index
  %r = arith.remsi %x, %d : index
  %sum = arith.addi %m, %r : index
  return %sum : index
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_i1
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_i1(%x: i1, %d: i1) -> i1 {
  %q = arith.divsi %x, %d : i1
  %m = arith.muli %q, %d : i1
  %r = arith.remsi %x, %d : i1
  %sum = arith.addi %m, %r : i1
  return %sum : i1
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_i8
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_i8(%x: i8, %d: i8) -> i8 {
  %q = arith.divsi %x, %d : i8
  %m = arith.muli %q, %d : i8
  %r = arith.remsi %x, %d : i8
  %sum = arith.addi %m, %r : i8
  return %sum : i8
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_i64
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_i64(%x: i64, %d: i64) -> i64 {
  %q = arith.divsi %x, %d : i64
  %m = arith.muli %q, %d : i64
  %r = arith.remsi %x, %d : i64
  %sum = arith.addi %m, %r : i64
  return %sum : i64
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_vector
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_vector(%x: vector<4xi32>, %d: vector<4xi32>) -> vector<4xi32> {
  %q = arith.divsi %x, %d : vector<4xi32>
  %m = arith.muli %q, %d : vector<4xi32>
  %r = arith.remsi %x, %d : vector<4xi32>
  %sum = arith.addi %m, %r : vector<4xi32>
  return %sum : vector<4xi32>
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_scalable_vector
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_scalable_vector(%x: vector<[4]xi32>, %d: vector<[4]xi32>) -> vector<[4]xi32> {
  %q = arith.divsi %x, %d : vector<[4]xi32>
  %m = arith.muli %q, %d : vector<[4]xi32>
  %r = arith.remsi %x, %d : vector<[4]xi32>
  %sum = arith.addi %m, %r : vector<[4]xi32>
  return %sum : vector<[4]xi32>
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_tensor
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_tensor(%x: tensor<2x3xi32>, %d: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %q = arith.divsi %x, %d : tensor<2x3xi32>
  %m = arith.muli %q, %d : tensor<2x3xi32>
  %r = arith.remsi %x, %d : tensor<2x3xi32>
  %sum = arith.addi %m, %r : tensor<2x3xi32>
  return %sum : tensor<2x3xi32>
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_dynamic_tensor
// CHECK-NEXT: return %arg0
func.func @recompose_signed_dividend_dynamic_tensor(%x: tensor<?xi32>, %d: tensor<?xi32>) -> tensor<?xi32> {
  %q = arith.divsi %x, %d : tensor<?xi32>
  %m = arith.muli %q, %d : tensor<?xi32>
  %r = arith.remsi %x, %d : tensor<?xi32>
  %sum = arith.addi %m, %r : tensor<?xi32>
  return %sum : tensor<?xi32>
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_flags
// CHECK-NEXT: return %arg0, %arg0, %arg0
func.func @recompose_signed_dividend_flags(%x: i32, %d: i32) -> (i32, i32, i32) {
  %q = arith.divsi %x, %d : i32
  %q_exact = arith.divsi %x, %d exact : i32
  %r = arith.remsi %x, %d : i32
  %m_exact = arith.muli %q_exact, %d : i32
  %sum_exact = arith.addi %m_exact, %r : i32
  %m_nsw = arith.muli %q, %d overflow<nsw> : i32
  %sum_nsw = arith.addi %m_nsw, %r overflow<nsw> : i32
  %m_nuw = arith.muli %q, %d overflow<nuw> : i32
  %sum_nuw = arith.addi %m_nuw, %r overflow<nuw> : i32
  return %sum_exact, %sum_nsw, %sum_nuw : i32, i32, i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_different_dividend
// CHECK: arith.divsi
// CHECK: arith.remsi
// CHECK: arith.addi
func.func @recompose_signed_dividend_different_dividend(%x: i32, %d: i32, %other: i32) -> i32 {
  %q = arith.divsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %r = arith.remsi %other, %d : i32
  %sum = arith.addi %m, %r : i32
  return %sum : i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_different_divisor
// CHECK: arith.divsi
// CHECK: arith.remsi
// CHECK: arith.addi
func.func @recompose_signed_dividend_different_divisor(%x: i32, %d: i32, %other: i32) -> i32 {
  %q = arith.divsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %r = arith.remsi %x, %other : i32
  %sum = arith.addi %m, %r : i32
  return %sum : i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_different_multiplier
// CHECK: arith.divsi
// CHECK: arith.remsi
// CHECK: arith.addi
func.func @recompose_signed_dividend_different_multiplier(%x: i32, %d: i32, %other: i32) -> i32 {
  %q = arith.divsi %x, %d : i32
  %m = arith.muli %q, %other : i32
  %r = arith.remsi %x, %d : i32
  %sum = arith.addi %m, %r : i32
  return %sum : i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_unsigned_division
// CHECK: arith.divui
// CHECK: arith.remsi
// CHECK: arith.addi
func.func @recompose_signed_dividend_unsigned_division(%x: i32, %d: i32) -> i32 {
  %q = arith.divui %x, %d : i32
  %m = arith.muli %q, %d : i32
  %r = arith.remsi %x, %d : i32
  %sum = arith.addi %m, %r : i32
  return %sum : i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_unsigned_remainder
// CHECK: arith.divsi
// CHECK: arith.remui
// CHECK: arith.addi
func.func @recompose_signed_dividend_unsigned_remainder(%x: i32, %d: i32) -> i32 {
  %q = arith.divsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %r = arith.remui %x, %d : i32
  %sum = arith.addi %m, %r : i32
  return %sum : i32
}

// -----

// CHECK-LABEL: @recompose_signed_dividend_floor_division
// CHECK: arith.floordivsi
// CHECK: arith.remsi
// CHECK: arith.addi
func.func @recompose_signed_dividend_floor_division(%x: i32, %d: i32) -> i32 {
  %q = arith.floordivsi %x, %d : i32
  %m = arith.muli %q, %d : i32
  %r = arith.remsi %x, %d : i32
  %sum = arith.addi %m, %r : i32
  return %sum : i32
}

// -----

// CHECK-LABEL: @recompose_unsigned_dividend_operand_orders
// CHECK-NEXT: return %arg0, %arg0, %arg0, %arg0
func.func @recompose_unsigned_dividend_operand_orders(%x: i32, %d: i32) -> (i32, i32, i32, i32) {
  %q = arith.divui %x, %d : i32
  %r = arith.remui %x, %d : i32
  %qd = arith.muli %q, %d : i32
  %dq = arith.muli %d, %q : i32
  %sum0 = arith.addi %qd, %r : i32
  %sum1 = arith.addi %dq, %r : i32
  %sum2 = arith.addi %r, %qd : i32
  %sum3 = arith.addi %r, %dq : i32
  return %sum0, %sum1, %sum2, %sum3 : i32, i32, i32, i32
}

// -----

// CHECK-LABEL: @recompose_unsigned_dividend_types
// CHECK-NEXT: return %arg0, %arg2, %arg4
func.func @recompose_unsigned_dividend_types(%x: index, %d: index, %vx: vector<4xi32>, %vd: vector<4xi32>, %tx: tensor<?xi32>, %td: tensor<?xi32>) -> (index, vector<4xi32>, tensor<?xi32>) {
  %q = arith.divui %x, %d : index
  %m = arith.muli %q, %d : index
  %r = arith.remui %x, %d : index
  %sum = arith.addi %m, %r : index
  %vq = arith.divui %vx, %vd : vector<4xi32>
  %vm = arith.muli %vq, %vd : vector<4xi32>
  %vr = arith.remui %vx, %vd : vector<4xi32>
  %vsum = arith.addi %vm, %vr : vector<4xi32>
  %tq = arith.divui %tx, %td : tensor<?xi32>
  %tm = arith.muli %tq, %td : tensor<?xi32>
  %tr = arith.remui %tx, %td : tensor<?xi32>
  %tsum = arith.addi %tm, %tr : tensor<?xi32>
  return %sum, %vsum, %tsum : index, vector<4xi32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: @recompose_unsigned_dividend_flags
// CHECK-NEXT: return %arg0, %arg0, %arg0
func.func @recompose_unsigned_dividend_flags(%x: i32, %d: i32) -> (i32, i32, i32) {
  %q = arith.divui %x, %d : i32
  %q_exact = arith.divui %x, %d exact : i32
  %r = arith.remui %x, %d : i32
  %m_exact = arith.muli %q_exact, %d : i32
  %sum_exact = arith.addi %m_exact, %r : i32
  %m_nsw = arith.muli %q, %d overflow<nsw> : i32
  %sum_nsw = arith.addi %m_nsw, %r overflow<nsw> : i32
  %m_nuw = arith.muli %q, %d overflow<nuw> : i32
  %sum_nuw = arith.addi %m_nuw, %r overflow<nuw> : i32
  return %sum_exact, %sum_nsw, %sum_nuw : i32, i32, i32
}

// -----

// CHECK-LABEL: @recompose_unsigned_dividend_mismatched_operands
// CHECK-COUNT-3: arith.addi
func.func @recompose_unsigned_dividend_mismatched_operands(%x: i32, %d: i32, %other: i32) -> (i32, i32, i32) {
  %q = arith.divui %x, %d : i32
  %m = arith.muli %q, %d : i32
  %r_other_x = arith.remui %other, %d : i32
  %sum_other_x = arith.addi %m, %r_other_x : i32
  %r_other_d = arith.remui %x, %other : i32
  %sum_other_d = arith.addi %m, %r_other_d : i32
  %r = arith.remui %x, %d : i32
  %m_other = arith.muli %q, %other : i32
  %sum_other_m = arith.addi %m_other, %r : i32
  return %sum_other_x, %sum_other_d, %sum_other_m : i32, i32, i32
}
