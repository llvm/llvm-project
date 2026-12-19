// RUN: mlir-opt %s -cse | FileCheck %s

// llvm.intr.matrix.multiply and llvm.intr.matrix.transpose are IntrNoMem in
// LLVM, so identical ops can be CSE'd.

// CHECK-LABEL: llvm.func @cse_matrix_multiply
// CHECK-SAME: (%[[LHS:.*]]: vector<4xf32>, %[[RHS:.*]]: vector<4xf32>)
// CHECK-NEXT: %[[MUL:.*]] = llvm.intr.matrix.multiply %[[LHS]], %[[RHS]], lhs_rows = 2, lhs_columns = 2, rhs_columns = 2 : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// CHECK-NEXT: %[[ADD:.*]] = llvm.fadd %[[MUL]], %[[MUL]] : vector<4xf32>
// CHECK-NEXT: llvm.return %[[ADD]] : vector<4xf32>
llvm.func @cse_matrix_multiply(%lhs: vector<4xf32>, %rhs: vector<4xf32>) -> vector<4xf32> {
  %0 = llvm.intr.matrix.multiply %lhs, %rhs, lhs_rows = 2, lhs_columns = 2, rhs_columns = 2 : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
  %1 = llvm.intr.matrix.multiply %lhs, %rhs, lhs_rows = 2, lhs_columns = 2, rhs_columns = 2 : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
  %2 = llvm.fadd %0, %1 : vector<4xf32>
  llvm.return %2 : vector<4xf32>
}

// CHECK-LABEL: llvm.func @cse_matrix_transpose
// CHECK-SAME: (%[[M:.*]]: vector<4xf32>)
// CHECK-NEXT: %[[T:.*]] = llvm.intr.matrix.transpose %[[M]], rows = 2, columns = 2 : vector<4xf32> into vector<4xf32>
// CHECK-NEXT: %[[ADD:.*]] = llvm.fadd %[[T]], %[[T]] : vector<4xf32>
// CHECK-NEXT: llvm.return %[[ADD]] : vector<4xf32>
llvm.func @cse_matrix_transpose(%m: vector<4xf32>) -> vector<4xf32> {
  %0 = llvm.intr.matrix.transpose %m, rows = 2, columns = 2 : vector<4xf32> into vector<4xf32>
  %1 = llvm.intr.matrix.transpose %m, rows = 2, columns = 2 : vector<4xf32> into vector<4xf32>
  %2 = llvm.fadd %0, %1 : vector<4xf32>
  llvm.return %2 : vector<4xf32>
}

// CHECK-LABEL: llvm.func @cse_vscale
// CHECK-NEXT: %[[SCALE:.*]] = "llvm.intr.vscale"() : () -> i64
// CHECK-NEXT: %[[SUM:.*]] = llvm.add %[[SCALE]], %[[SCALE]] : i64
// CHECK-NEXT: llvm.return %[[SUM]] : i64
llvm.func @cse_vscale() -> i64 {
  %a = "llvm.intr.vscale"() : () -> i64
  %b = "llvm.intr.vscale"() : () -> i64
  %sum = llvm.add %a, %b : i64
  llvm.return %sum : i64
}
