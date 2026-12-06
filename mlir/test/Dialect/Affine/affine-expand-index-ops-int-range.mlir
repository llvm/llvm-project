// RUN: mlir-opt %s -affine-expand-index-ops="use-int-range-analysis=true" -split-input-file | FileCheck %s

// A non-negative loop induction variable needs no signed floor correction and
// lowers directly to unsigned division and remainder.

// CHECK-LABEL: @delinearize_non_negative_static_basis
//  CHECK-SAME:    (%[[ARG0:.+]]: memref<?xindex>, %[[BOUND:.+]]: index)
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C2:.+]] = arith.constant 2 : index
//   CHECK-DAG:   %[[C224:.+]] = arith.constant 224 : index
//   CHECK-DAG:   %[[C50176:.+]] = arith.constant 50176 : index
//       CHECK:   scf.for %[[IDX:.+]] = %[[C0]] to %[[BOUND]] step %[[C1]] {
//  CHECK-NEXT:     %[[N:.+]] = arith.divui %[[IDX]], %[[C50176]] : index
//  CHECK-NEXT:     %[[P_MOD:.+]] = arith.remui %[[IDX]], %[[C50176]] : index
//  CHECK-NEXT:     %[[P:.+]] = arith.divui %[[P_MOD]], %[[C224]] : index
//  CHECK-NEXT:     %[[Q:.+]] = arith.remui %[[IDX]], %[[C224]] : index
//  CHECK-NEXT:     memref.store %[[N]], %[[ARG0]][%[[C0]]] : memref<?xindex>
//  CHECK-NEXT:     memref.store %[[P]], %[[ARG0]][%[[C1]]] : memref<?xindex>
//  CHECK-NEXT:     memref.store %[[Q]], %[[ARG0]][%[[C2]]] : memref<?xindex>
//  CHECK-NEXT:   }
func.func @delinearize_non_negative_static_basis(%arg0: memref<?xindex>, %bound: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %linear_index = %c0 to %bound step %c1 {
    %1:3 = affine.delinearize_index %linear_index into (16, 224, 224) : index, index, index
    memref.store %1#0, %arg0[%c0] : memref<?xindex>
    memref.store %1#1, %arg0[%c1] : memref<?xindex>
    memref.store %1#2, %arg0[%c2] : memref<?xindex>
  }
  return
}

// -----

// Dynamic basis operands are strictly positive by the op contract, so a
// provably non-negative linear index still lowers to unsigned ops even when the
// basis operands have no static range constraints.

// CHECK-LABEL: @delinearize_non_negative_dynamic_basis
//  CHECK-SAME:    (%[[ARG0:.+]]: memref<?xindex>, %[[BOUND:.+]]: index, %[[B1:.+]]: index, %[[B2:.+]]: index)
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C2:.+]] = arith.constant 2 : index
//       CHECK:   scf.for %[[IDX:.+]] = %[[C0]] to %[[BOUND]] step %[[C1]] {
//  CHECK-NEXT:     %[[STRIDE1:.+]] = arith.muli %[[B2]], %[[B1]] overflow<nsw, nuw> : index
//  CHECK-NEXT:     %[[N:.+]] = arith.divui %[[IDX]], %[[STRIDE1]] : index
//  CHECK-NEXT:     %[[P_MOD:.+]] = arith.remui %[[IDX]], %[[STRIDE1]] : index
//  CHECK-NEXT:     %[[P:.+]] = arith.divui %[[P_MOD]], %[[B2]] : index
//  CHECK-NEXT:     %[[Q:.+]] = arith.remui %[[IDX]], %[[B2]] : index
//  CHECK-NEXT:     memref.store %[[N]], %[[ARG0]][%[[C0]]] : memref<?xindex>
//  CHECK-NEXT:     memref.store %[[P]], %[[ARG0]][%[[C1]]] : memref<?xindex>
//  CHECK-NEXT:     memref.store %[[Q]], %[[ARG0]][%[[C2]]] : memref<?xindex>
//  CHECK-NEXT:   }
func.func @delinearize_non_negative_dynamic_basis(%arg0: memref<?xindex>, %bound: index, %b1: index, %b2: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %linear_index = %c0 to %bound step %c1 {
    %1:3 = affine.delinearize_index %linear_index into (%b1, %b2) : index, index, index
    memref.store %1#0, %arg0[%c0] : memref<?xindex>
    memref.store %1#1, %arg0[%c1] : memref<?xindex>
    memref.store %1#2, %arg0[%c2] : memref<?xindex>
  }
  return
}

// -----

// GPU thread IDs are non-negative by construction (on 64-bit index), and
// expanding them unsigned should not materialize a dead zero constant.

// CHECK-LABEL: @delinearize_gpu_thread_id
//  CHECK-NEXT:   %[[C8:.+]] = arith.constant 8 : index
//  CHECK-NEXT:   %[[TID:.+]] = gpu.thread_id x
//  CHECK-NEXT:   %[[DIV:.+]] = arith.divui %[[TID]], %[[C8]]
//  CHECK-NEXT:   %[[REM:.+]] = arith.remui %[[TID]], %[[C8]]
//  CHECK-NEXT:   return %[[DIV]], %[[REM]]
func.func @delinearize_gpu_thread_id() -> (index, index) {
  %tid = gpu.thread_id x
  %0:2 = affine.delinearize_index %tid into (4, 8) : index, index
  return %0#0, %0#1 : index, index
}

// -----

// Wrapping arithmetic without `nsw` can wrap to a negative value at 64 bits
// and must stay on the signed path, whereas `nsw` guarantees non-negativity.

// CHECK-LABEL: @delinearize_wrapping_addi_64bit
//  CHECK-SAME:    (%[[X:.+]]: index)
//       CHECK:   %[[SUM:.+]] = arith.addi
//       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[SUM]]
//       CHECK:   %[[REM:.+]] = arith.remsi %[[SUM]]
//       CHECK:   arith.cmpi slt, %[[REM]]
//       CHECK:   %[[MOD:.+]] = arith.select
//       CHECK:   return %[[DIV]], %[[MOD]]
func.func @delinearize_wrapping_addi_64bit(%x: index) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %nn = arith.maxsi %x, %c0 : index
  %sum = arith.addi %nn, %c1 : index
  %0:2 = affine.delinearize_index %sum into (4, 8) : index, index
  return %0#0, %0#1 : index, index
}

// CHECK-LABEL: @delinearize_wrapping_addi_int64_max
//  CHECK-SAME:    (%[[X:.+]]: index)
//       CHECK:   %[[SUM:.+]] = arith.addi
//       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[SUM]]
//       CHECK:   %[[REM:.+]] = arith.remsi %[[SUM]]
//       CHECK:   arith.cmpi slt, %[[REM]]
//       CHECK:   %[[MOD:.+]] = arith.select
//       CHECK:   return %[[DIV]], %[[MOD]]
func.func @delinearize_wrapping_addi_int64_max(%x: index) -> (index, index) {
  %c1 = arith.constant 1 : index
  %cmax = arith.constant 9223372036854775807 : index
  %pos = arith.maxsi %x, %c1 : index
  %sum = arith.addi %pos, %cmax : index
  %0:2 = affine.delinearize_index %sum into (4, 8) : index, index
  return %0#0, %0#1 : index, index
}

// CHECK-LABEL: @delinearize_nsw_addi_64bit
//  CHECK-SAME:    (%[[X:.+]]: index)
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C8:.+]] = arith.constant 8 : index
//       CHECK:   %[[NN:.+]] = arith.maxsi %[[X]], %[[C0]] : index
//  CHECK-NEXT:   %[[SUM:.+]] = arith.addi %[[NN]], %[[C1]] overflow<nsw> : index
//  CHECK-NEXT:   %[[DIV:.+]] = arith.divui %[[SUM]], %[[C8]] : index
//  CHECK-NEXT:   %[[REM:.+]] = arith.remui %[[SUM]], %[[C8]] : index
//  CHECK-NEXT:   return %[[DIV]], %[[REM]] : index, index
func.func @delinearize_nsw_addi_64bit(%x: index) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %nn = arith.maxsi %x, %c0 : index
  %sum = arith.addi %nn, %c1 overflow<nsw> : index
  %0:2 = affine.delinearize_index %sum into (4, 8) : index, index
  return %0#0, %0#1 : index, index
}

// -----

// When DataLayout specifies an index bitwidth narrower than the 64-bit
// internal modeling width of `IntegerRangeAnalysis`, stay conservatively on
// the signed path.

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32 : i32>>} {
  // CHECK-LABEL: @delinearize_gpu_thread_id_i32_stays_signed
  //       CHECK:   %[[TID:.+]] = gpu.thread_id x upper_bound 64
  //       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[TID]]
  //       CHECK:   %[[REM:.+]] = arith.remsi %[[TID]]
  //       CHECK:   arith.cmpi slt, %[[REM]]
  //       CHECK:   %[[MOD:.+]] = arith.select
  //       CHECK:   return %[[DIV]], %[[MOD]]
  func.func @delinearize_gpu_thread_id_i32_stays_signed() -> (index, index) {
    %tid = gpu.thread_id x upper_bound 64
    %0:2 = affine.delinearize_index %tid into (4, 8) : index, index
    return %0#0, %0#1 : index, index
  }

  // CHECK-LABEL: @delinearize_i32_wrapping_producer
  //  CHECK-SAME:    (%[[X:.+]]: index)
  //       CHECK:   %[[IDX:.+]] = arith.divsi
  //       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[IDX]]
  //       CHECK:   %[[REM:.+]] = arith.remsi %[[IDX]]
  //       CHECK:   arith.cmpi slt, %[[REM]]
  //       CHECK:   %[[MOD:.+]] = arith.select
  //       CHECK:   return %[[DIV]], %[[MOD]]
  func.func @delinearize_i32_wrapping_producer(%x: index) -> (index, index) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cmax = arith.constant 2147483647 : index
    %a = arith.minui %x, %cmax : index
    %s = arith.addi %a, %c1 : index
    %idx = arith.divsi %s, %c2 : index
    %0:2 = affine.delinearize_index %idx into (4, 8) : index, index
    return %0#0, %0#1 : index, index
  }
}

// -----

// A loop induction variable that may be negative must keep the signed floor
// correction path.

// CHECK-LABEL: @delinearize_potentially_negative_loop
//       CHECK:   scf.for %[[IDX:.+]] =
//       CHECK:     arith.floordivsi %[[IDX]]
//       CHECK:     arith.remsi %[[IDX]]
//       CHECK:     arith.cmpi slt
//       CHECK:     arith.select
func.func @delinearize_potentially_negative_loop(%arg0: memref<?xindex>, %bound: index) {
  %c_neg1 = arith.constant -1 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %linear_index = %c_neg1 to %bound step %c1 {
    %1:2 = affine.delinearize_index %linear_index into (4, 8) : index, index
    memref.store %1#0, %arg0[%c0] : memref<?xindex>
    memref.store %1#1, %arg0[%c1] : memref<?xindex>
  }
  return
}

// -----

// An unsigned loop whose upper bound is dynamic can cross INT64_MAX (becoming
// negative as a signed index) and must stay on the signed path, whereas an
// unsigned loop bounded below INT64_MAX lowers to unsigned ops.

// CHECK-LABEL: @delinearize_unsigned_loop_dynamic_ub_stays_signed
//       CHECK:   scf.for unsigned %[[IDX:.+]] =
//       CHECK:     arith.floordivsi %[[IDX]]
//       CHECK:     arith.remsi %[[IDX]]
//       CHECK:     arith.cmpi slt
//       CHECK:     arith.select
func.func @delinearize_unsigned_loop_dynamic_ub_stays_signed(%arg0: memref<?xindex>, %bound: index) {
  %lb = arith.constant 9223372036854775805 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for unsigned %linear_index = %lb to %bound step %c1 {
    %1:2 = affine.delinearize_index %linear_index into (4, 8) : index, index
    memref.store %1#0, %arg0[%c0] : memref<?xindex>
    memref.store %1#1, %arg0[%c1] : memref<?xindex>
  }
  return
}

// CHECK-LABEL: @delinearize_unsigned_loop_bounded_non_negative
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C8:.+]] = arith.constant 8 : index
//   CHECK-DAG:   %[[C100:.+]] = arith.constant 100 : index
//       CHECK:   scf.for unsigned %[[IDX:.+]] = %[[C0]] to %[[C100]] step %[[C1]] {
//  CHECK-NEXT:     %[[DIV:.+]] = arith.divui %[[IDX]], %[[C8]] : index
//  CHECK-NEXT:     %[[REM:.+]] = arith.remui %[[IDX]], %[[C8]] : index
func.func @delinearize_unsigned_loop_bounded_non_negative(%arg0: memref<?xindex>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  scf.for unsigned %linear_index = %c0 to %c100 step %c1 {
    %1:2 = affine.delinearize_index %linear_index into (4, 8) : index, index
    memref.store %1#0, %arg0[%c0] : memref<?xindex>
    memref.store %1#1, %arg0[%c1] : memref<?xindex>
  }
  return
}

// -----

// Vector linear indices are not analyzed and stay on the signed path even when
// built from a non-negative scalar.

// CHECK-LABEL: @delinearize_vector_from_non_negative
//       CHECK:   scf.for %[[IDX:.+]] =
//       CHECK:     %[[VEC:.+]] = vector.broadcast %[[IDX]] : index to vector<4xindex>
//       CHECK:     arith.floordivsi %[[VEC]]
//       CHECK:     arith.remsi %[[VEC]]
//       CHECK:     arith.cmpi slt
//       CHECK:     arith.select
func.func @delinearize_vector_from_non_negative(%arg0: memref<?xvector<4xindex>>, %bound: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %bound step %c1 {
    %vec = vector.broadcast %iv : index to vector<4xindex>
    %0:2 = affine.delinearize_index %vec into (4, 8) : vector<4xindex>, vector<4xindex>
    memref.store %0#0, %arg0[%c0] : memref<?xvector<4xindex>>
    memref.store %0#1, %arg0[%c1] : memref<?xvector<4xindex>>
  }
  return
}
