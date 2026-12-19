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

// CHECK-LABEL: llvm.func @cse_matrix_column_major_load
// CHECK-SAME: (%[[PTR:.*]]: !llvm.ptr, %[[STRIDE:.*]]: i64)
// CHECK-NEXT: %[[LD:.*]] = llvm.intr.matrix.column.major.load %[[PTR]], <stride = %[[STRIDE]]>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
// CHECK-NEXT: %[[ADD:.*]] = llvm.add %[[LD]], %[[LD]] : vector<4xi32>
// CHECK-NEXT: llvm.return %[[ADD]] : vector<4xi32>
llvm.func @cse_matrix_column_major_load(%ptr: !llvm.ptr, %stride: i64) -> vector<4xi32> {
  %0 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
  %1 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
  %2 = llvm.add %0, %1 : vector<4xi32>
  llvm.return %2 : vector<4xi32>
}

// CHECK-LABEL: llvm.func @no_cse_matrix_column_major_load_volatile
// CHECK-SAME: (%[[PTR:.*]]: !llvm.ptr, %[[STRIDE:.*]]: i64)
// CHECK-NEXT: %[[LD0:.*]] = llvm.intr.matrix.column.major.load %[[PTR]], <stride = %[[STRIDE]]>, is_volatile = true, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
// CHECK-NEXT: %[[LD1:.*]] = llvm.intr.matrix.column.major.load %[[PTR]], <stride = %[[STRIDE]]>, is_volatile = true, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
// CHECK-NEXT: %[[ADD:.*]] = llvm.add %[[LD0]], %[[LD1]] : vector<4xi32>
// CHECK-NEXT: llvm.return %[[ADD]] : vector<4xi32>
llvm.func @no_cse_matrix_column_major_load_volatile(%ptr: !llvm.ptr, %stride: i64) -> vector<4xi32> {
  %0 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>, is_volatile = true, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
  %1 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>, is_volatile = true, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
  %2 = llvm.add %0, %1 : vector<4xi32>
  llvm.return %2 : vector<4xi32>
}

// CHECK-LABEL: llvm.func @no_cse_matrix_column_major_load_intervening_store
// CHECK-SAME: (%[[PTR:.*]]: !llvm.ptr, %[[STRIDE:.*]]: i64, %[[M:.*]]: vector<4xi32>)
// CHECK-NEXT: %[[LD0:.*]] = llvm.intr.matrix.column.major.load %[[PTR]], <stride = %[[STRIDE]]>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
// CHECK-NEXT: llvm.intr.matrix.column.major.store %[[M]], %[[PTR]], <stride = %[[STRIDE]]>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> to !llvm.ptr stride i64
// CHECK-NEXT: %[[LD1:.*]] = llvm.intr.matrix.column.major.load %[[PTR]], <stride = %[[STRIDE]]>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
// CHECK-NEXT: %[[ADD:.*]] = llvm.add %[[LD0]], %[[LD1]] : vector<4xi32>
// CHECK-NEXT: llvm.return %[[ADD]] : vector<4xi32>
llvm.func @no_cse_matrix_column_major_load_intervening_store(%ptr: !llvm.ptr, %stride: i64, %m: vector<4xi32>) -> vector<4xi32> {
  %0 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
  llvm.intr.matrix.column.major.store %m, %ptr, <stride=%stride>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> to !llvm.ptr stride i64
  %1 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>, is_volatile = false, rows = 2, columns = 2 : vector<4xi32> from !llvm.ptr stride i64
  %2 = llvm.add %0, %1 : vector<4xi32>
  llvm.return %2 : vector<4xi32>
}
