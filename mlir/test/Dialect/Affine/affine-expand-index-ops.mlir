// RUN: mlir-opt %s -affine-expand-index-ops -split-input-file | FileCheck %s --check-prefixes=CHECK,SIGNED
// RUN: mlir-opt %s -affine-expand-index-ops="use-int-range-analysis=true" -split-input-file | FileCheck %s --check-prefixes=CHECK,INT-RANGE

// CHECK-LABEL: @delinearize_static_basis
//  CHECK-SAME:    (%[[IDX:.+]]: index)
//   CHECK-DAG:   %[[C224:.+]] = arith.constant 224 : index
//   CHECK-DAG:   %[[C50176:.+]] = arith.constant 50176 : index
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//       CHECK:   %[[N:.+]] = arith.floordivsi %[[IDX]], %[[C50176]]
//   CHECK-DAG:   %[[P_REM:.+]] = arith.remsi %[[IDX]], %[[C50176]]
//   CHECK-DAG:   %[[P_NEG:.+]] = arith.cmpi slt, %[[P_REM]], %[[C0]]
//   CHECK-DAG:   %[[P_SHIFTED:.+]] = arith.addi %[[P_REM]], %[[C50176]] overflow<nsw>
//   CHECK-DAG:   %[[P_MOD:.+]] = arith.select %[[P_NEG]], %[[P_SHIFTED]], %[[P_REM]]
//       CHECK:   %[[P:.+]] = arith.divsi %[[P_MOD]], %[[C224]]
//   CHECK-DAG:   %[[Q_REM:.+]] = arith.remsi %[[IDX]], %[[C224]]
//   CHECK-DAG:   %[[Q_NEG:.+]] = arith.cmpi slt, %[[Q_REM]], %[[C0]]
//   CHECK-DAG:   %[[Q_SHIFTED:.+]] = arith.addi %[[Q_REM]], %[[C224]] overflow<nsw>
//       CHECK:   %[[Q:.+]] = arith.select %[[Q_NEG]], %[[Q_SHIFTED]], %[[Q_REM]]
//       CHECK:   return %[[N]], %[[P]], %[[Q]]
func.func @delinearize_static_basis(%linear_index: index) -> (index, index, index) {
  %1:3 = affine.delinearize_index %linear_index into (16, 224, 224) : index, index, index
  return %1#0, %1#1, %1#2 : index, index, index
}

// -----

// CHECK-LABEL: @delinearize_dynamic_basis
//  CHECK-SAME:    (%[[IDX:.+]]: index, %[[MEMREF:.+]]: memref
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C2:.+]] = arith.constant 2 : index
//       CHECK:  %[[DIM1:.+]] = memref.dim %[[MEMREF]], %[[C1]] :
//       CHECK:  %[[DIM2:.+]] = memref.dim %[[MEMREF]], %[[C2]] :
//       CHECK:  %[[STRIDE1:.+]] = arith.muli %[[DIM2]], %[[DIM1]] overflow<nsw, nuw>
//       CHECK:  %[[N:.+]] = arith.floordivsi %[[IDX]], %[[STRIDE1]]
//   CHECK-DAG:  %[[P_REM:.+]] = arith.remsi %[[IDX]], %[[STRIDE1]]
//   CHECK-DAG:  %[[P_NEG:.+]] = arith.cmpi slt, %[[P_REM]], %[[C0]]
//   CHECK-DAG:  %[[P_SHIFTED:.+]] = arith.addi %[[P_REM]], %[[STRIDE1]] overflow<nsw>
//   CHECK-DAG:  %[[P_MOD:.+]] = arith.select %[[P_NEG]], %[[P_SHIFTED]], %[[P_REM]]
//       CHECK:  %[[P:.+]] = arith.divsi %[[P_MOD]], %[[DIM2]]
//   CHECK-DAG:  %[[Q_REM:.+]] = arith.remsi %[[IDX]], %[[DIM2]]
//   CHECK-DAG:  %[[Q_NEG:.+]] = arith.cmpi slt, %[[Q_REM]], %[[C0]]
//   CHECK-DAG:  %[[Q_SHIFTED:.+]] = arith.addi %[[Q_REM]], %[[DIM2]] overflow<nsw>
//       CHECK:  %[[Q:.+]] = arith.select %[[Q_NEG]], %[[Q_SHIFTED]], %[[Q_REM]]
//       CHECK:   return %[[N]], %[[P]], %[[Q]]
func.func @delinearize_dynamic_basis(%linear_index: index, %src: memref<?x?x?xf32>) -> (index, index, index) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %b1 = memref.dim %src, %c1 : memref<?x?x?xf32>
  %b2 = memref.dim %src, %c2 : memref<?x?x?xf32>
  // Note: no outer bound.
  %1:3 = affine.delinearize_index %linear_index into (%b1, %b2) : index, index, index
  return %1#0, %1#1, %1#2 : index, index, index
}

// -----

// CHECK-LABEL: @linearize_static
// CHECK-SAME: (%[[arg0:.+]]: index, %[[arg1:.+]]: index, %[[arg2:.+]]: index)
// CHECK-DAG: %[[C5:.+]] = arith.constant 5 : index
// CHECK-DAG: %[[C15:.+]] = arith.constant 15 : index
// CHECK: %[[scaled_0:.+]] = arith.muli %[[arg0]], %[[C15]] overflow<nsw>
// CHECK: %[[scaled_1:.+]] = arith.muli %[[arg1]], %[[C5]] overflow<nsw>
// CHECK: %[[val_0:.+]] = arith.addi %[[scaled_0]], %[[scaled_1]] overflow<nsw>
// CHECK: %[[val_1:.+]] = arith.addi %[[val_0]], %[[arg2]] overflow<nsw>
// CHECK: return %[[val_1]]
func.func @linearize_static(%arg0: index, %arg1: index, %arg2: index) -> index {
  %0 = affine.linearize_index [%arg0, %arg1, %arg2] by (2, 3, 5) : index
  func.return %0 : index
}

// -----

// CHECK-LABEL: @linearize_dynamic
// CHECK-SAME: (%[[arg0:.+]]: index, %[[arg1:.+]]: index, %[[arg2:.+]]: index, %[[arg3:.+]]: index, %[[arg4:.+]]: index)
// CHECK: %[[stride_0:.+]] = arith.muli %[[arg4]], %[[arg3]] overflow<nsw>
// CHECK: %[[scaled_0:.+]] = arith.muli %[[arg0]], %[[stride_0]] overflow<nsw>
// CHECK: %[[scaled_1:.+]] = arith.muli %[[arg1]], %[[arg4]] overflow<nsw>
// CHECK: %[[val_0:.+]] = arith.addi %[[scaled_0]], %[[scaled_1]] overflow<nsw>
// CHECK: %[[val_1:.+]] = arith.addi %[[val_0]], %[[arg2]] overflow<nsw>
// CHECK: return %[[val_1]]
func.func @linearize_dynamic(%arg0: index, %arg1: index, %arg2: index, %arg3: index, %arg4: index) -> index {
  // Note: no outer bounds
  %0 = affine.linearize_index [%arg0, %arg1, %arg2] by (%arg3, %arg4) : index
  func.return %0 : index
}

// -----

// CHECK-LABEL: @linearize_dynamic_disjoint
// CHECK-SAME: (%[[arg0:.+]]: index, %[[arg1:.+]]: index, %[[arg2:.+]]: index, %[[arg3:.+]]: index, %[[arg4:.+]]: index)
// CHECK: %[[stride_0:.+]] = arith.muli %[[arg4]], %[[arg3]] overflow<nsw, nuw>
// CHECK: %[[scaled_0:.+]] = arith.muli %[[arg0]], %[[stride_0]] overflow<nsw>
// CHECK: %[[scaled_1:.+]] = arith.muli %[[arg1]], %[[arg4]] overflow<nsw>
// CHECK: %[[val_0:.+]] = arith.addi %[[scaled_0]], %[[scaled_1]] overflow<nsw>
// CHECK: %[[val_1:.+]] = arith.addi %[[val_0]], %[[arg2]] overflow<nsw>
// CHECK: return %[[val_1]]
func.func @linearize_dynamic_disjoint(%arg0: index, %arg1: index, %arg2: index, %arg3: index, %arg4: index) -> index {
  // Note: no outer bounds
  %0 = affine.linearize_index disjoint [%arg0, %arg1, %arg2] by (%arg3, %arg4) : index
  func.return %0 : index
}

// -----

// CHECK-LABEL: @linearize_sort_adds
// CHECK-SAME: (%[[arg0:.+]]: memref<?xi32>, %[[arg1:.+]]: index, %[[arg2:.+]]: index)
// CHECK-DAG: %[[C4:.+]] = arith.constant 4 : index
// CHECK: scf.for %[[arg3:.+]] = %{{.*}} to %[[arg2]] step %{{.*}} {
// CHECK: scf.for %[[arg4:.+]] = %{{.*}} to %[[C4]] step %{{.*}} {
// CHECK: %[[stride_0:.+]] = arith.muli %[[arg2]], %[[C4]] overflow<nsw, nuw>
// CHECK: %[[scaled_0:.+]] = arith.muli %[[arg1]], %[[stride_0]] overflow<nsw>
// CHECK: %[[scaled_1:.+]] = arith.muli %[[arg4]], %[[arg2]] overflow<nsw>
// Note: even though %arg3 has a lower stride, we add it first
// CHECK: %[[val_0_2:.+]] = arith.addi %[[scaled_0]], %[[arg3]] overflow<nsw>
// CHECK: %[[val_1:.+]] = arith.addi %[[val_0_2]], %[[scaled_1]] overflow<nsw>
// CHECK: memref.store %{{.*}}, %[[arg0]][%[[val_1]]]
func.func @linearize_sort_adds(%arg0: memref<?xi32>, %arg1: index, %arg2: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c0_i32 = arith.constant 0 : i32
  scf.for %arg3 = %c0 to %arg2 step %c1 {
    scf.for %arg4 = %c0 to %c4 step %c1 {
      %idx = affine.linearize_index disjoint [%arg1, %arg4, %arg3] by (4, %arg2) : index
      memref.store %c0_i32, %arg0[%idx] : memref<?xi32>
    }
  }
  return
}

// -----

// CHECK-LABEL: @delinearize_vector
// CHECK-SAME:    (%[[VEC:.+]]: vector<4xindex>)
// CHECK-DAG:     %[[C8:.+]] = arith.constant dense<8> : vector<4xindex>
// CHECK-DAG:     %[[C0:.+]] = arith.constant dense<0> : vector<4xindex>
// CHECK:         %[[DIV:.+]] = arith.floordivsi %[[VEC]], %[[C8]]
// CHECK:         %[[REM:.+]] = arith.remsi %[[VEC]], %[[C8]]
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[REM]], %[[C0]]
// CHECK:         %[[ADD:.+]] = arith.addi %[[REM]], %[[C8]] overflow<nsw>
// CHECK:         %[[MOD:.+]] = arith.select %[[NEG]], %[[ADD]], %[[REM]]
// CHECK:         return %[[DIV]], %[[MOD]]
func.func @delinearize_vector(%vec: vector<4xindex>) -> (vector<4xindex>, vector<4xindex>) {
  %0:2 = affine.delinearize_index %vec into (4, 8) : vector<4xindex>, vector<4xindex>
  return %0#0, %0#1 : vector<4xindex>, vector<4xindex>
}

// -----

// CHECK-LABEL: @linearize_vector
// CHECK-SAME:    (%[[V0:.+]]: vector<4xindex>, %[[V1:.+]]: vector<4xindex>)
// CHECK-DAG:     %[[C8:.+]] = arith.constant dense<8> : vector<4xindex>
// CHECK:         %[[MUL:.+]] = arith.muli %[[V0]], %[[C8]] overflow<nsw>
// CHECK:         %[[ADD:.+]] = arith.addi %[[MUL]], %[[V1]] overflow<nsw>
// CHECK:         return %[[ADD]]
func.func @linearize_vector(%v0: vector<4xindex>, %v1: vector<4xindex>) -> vector<4xindex> {
  %0 = affine.linearize_index [%v0, %v1] by (4, 8) : vector<4xindex>
  return %0 : vector<4xindex>
}

// -----

// CHECK-LABEL: @delinearize_vector_dynamic
// CHECK-SAME:    (%[[VEC:.+]]: vector<4xindex>, %[[B:.+]]: index)
// CHECK-DAG:     %[[C0:.+]] = arith.constant dense<0> : vector<4xindex>
// CHECK:         %[[BCAST:.+]] = vector.broadcast %[[B]] : index to vector<4xindex>
// CHECK:         %[[DIV:.+]] = arith.floordivsi %[[VEC]], %[[BCAST]]
// CHECK:         %[[REM:.+]] = arith.remsi %[[VEC]], %[[BCAST]]
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[REM]], %[[C0]]
// CHECK:         %[[ADD:.+]] = arith.addi %[[REM]], %[[BCAST]] overflow<nsw>
// CHECK:         %[[MOD:.+]] = arith.select %[[NEG]], %[[ADD]], %[[REM]]
// CHECK:         return %[[DIV]], %[[MOD]]
func.func @delinearize_vector_dynamic(%vec: vector<4xindex>, %b: index) -> (vector<4xindex>, vector<4xindex>) {
  %0:2 = affine.delinearize_index %vec into (4, %b) : vector<4xindex>, vector<4xindex>
  return %0#0, %0#1 : vector<4xindex>, vector<4xindex>
}

// -----

// A non-negative loop induction variable stays on the signed path by default
// and lowers directly to unsigned division and remainder with
// `use-int-range-analysis=true`.

// CHECK-LABEL: @delinearize_non_negative_static_basis
//  CHECK-SAME:    (%[[ARG0:.+]]: memref<?xindex>, %[[BOUND:.+]]: index)
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C50176:.+]] = arith.constant 50176 : index
// INT-RANGE-DAG: %[[C2:.+]] = arith.constant 2 : index
// INT-RANGE-DAG: %[[C224:.+]] = arith.constant 224 : index
//       CHECK:   scf.for %[[IDX:.+]] = %[[C0]] to %[[BOUND]] step %[[C1]] {
//      SIGNED:     arith.floordivsi %[[IDX]], %[[C50176]] :
//      SIGNED:     arith.remsi %[[IDX]], %[[C50176]] :
//   INT-RANGE:     %[[N:.+]] = arith.divui %[[IDX]], %[[C50176]] :
//   INT-RANGE:     %[[P_MOD:.+]] = arith.remui %[[IDX]], %[[C50176]] :
//   INT-RANGE:     %[[P:.+]] = arith.divui %[[P_MOD]], %[[C224]] :
//   INT-RANGE:     %[[Q:.+]] = arith.remui %[[IDX]], %[[C224]] :
//   INT-RANGE:     memref.store %[[N]], %[[ARG0]][%[[C0]]] :
//   INT-RANGE:     memref.store %[[P]], %[[ARG0]][%[[C1]]] :
//   INT-RANGE:     memref.store %[[Q]], %[[ARG0]][%[[C2]]] :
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
// provably non-negative linear index still lowers to unsigned ops when
// `use-int-range-analysis=true` even when the basis operands have no static
// range constraints.

// CHECK-LABEL: @delinearize_non_negative_dynamic_basis
//  CHECK-SAME:    (%[[ARG0:.+]]: memref<?xindex>, %[[BOUND:.+]]: index, %[[B1:.+]]: index, %[[B2:.+]]: index)
//   CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//   CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
// INT-RANGE-DAG: %[[C2:.+]] = arith.constant 2 : index
//       CHECK:   scf.for %[[IDX:.+]] = %[[C0]] to %[[BOUND]] step %[[C1]] {
//       CHECK:     %[[STRIDE1:.+]] = arith.muli %[[B2]], %[[B1]] overflow<nsw, nuw> :
//      SIGNED:     arith.floordivsi %[[IDX]], %[[STRIDE1]] :
//      SIGNED:     arith.remsi %[[IDX]], %[[STRIDE1]] :
//   INT-RANGE:     %[[N:.+]] = arith.divui %[[IDX]], %[[STRIDE1]] :
//   INT-RANGE:     %[[P_MOD:.+]] = arith.remui %[[IDX]], %[[STRIDE1]] :
//   INT-RANGE:     %[[P:.+]] = arith.divui %[[P_MOD]], %[[B2]] :
//   INT-RANGE:     %[[Q:.+]] = arith.remui %[[IDX]], %[[B2]] :
//   INT-RANGE:     memref.store %[[N]], %[[ARG0]][%[[C0]]] :
//   INT-RANGE:     memref.store %[[P]], %[[ARG0]][%[[C1]]] :
//   INT-RANGE:     memref.store %[[Q]], %[[ARG0]][%[[C2]]] :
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

// GPU thread IDs are non-negative by construction (on 64-bit index). By
// default (`use-int-range-analysis=false`) they stay on the signed path; with
// `use-int-range-analysis=true` they lower to unsigned ops.

// CHECK-LABEL: @delinearize_gpu_thread_id
//   CHECK-DAG:   %[[C8:.+]] = arith.constant 8 : index
//   CHECK-DAG:   %[[TID:.+]] = gpu.thread_id x
//      SIGNED:   %[[DIV:.+]] = arith.floordivsi %[[TID]], %[[C8]] :
//      SIGNED:   %[[REM:.+]] = arith.remsi %[[TID]], %[[C8]] :
//      SIGNED:   %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//      SIGNED:   return %[[DIV]], %[[MOD]] :
//   INT-RANGE:   %[[DIV:.+]] = arith.divui %[[TID]], %[[C8]] :
//   INT-RANGE:   %[[REM:.+]] = arith.remui %[[TID]], %[[C8]] :
//   INT-RANGE:   return %[[DIV]], %[[REM]] :
func.func @delinearize_gpu_thread_id() -> (index, index) {
  %tid = gpu.thread_id x
  %0:2 = affine.delinearize_index %tid into (4, 8) : index, index
  return %0#0, %0#1 : index, index
}

// -----

// Wrapping arithmetic without `nsw` can wrap to a negative value at 64 bits
// and must stay on the signed path, whereas `nsw` allows integer range
// analysis to prove non-negativity when `use-int-range-analysis=true`.

// CHECK-LABEL: @delinearize_wrapping_addi_64bit
//       CHECK:   %[[SUM:.+]] = arith.addi
//       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[SUM]],
//       CHECK:   %[[REM:.+]] = arith.remsi %[[SUM]],
//       CHECK:   %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//       CHECK:   return %[[DIV]], %[[MOD]] :
func.func @delinearize_wrapping_addi_64bit(%x: index) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %nn = arith.maxsi %x, %c0 : index
  %sum = arith.addi %nn, %c1 : index
  %0:2 = affine.delinearize_index %sum into (4, 8) : index, index
  return %0#0, %0#1 : index, index
}

// CHECK-LABEL: @delinearize_wrapping_addi_int64_max
//       CHECK:   %[[SUM:.+]] = arith.addi
//       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[SUM]],
//       CHECK:   %[[REM:.+]] = arith.remsi %[[SUM]],
//       CHECK:   %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//       CHECK:   return %[[DIV]], %[[MOD]] :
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
//       CHECK:   %[[NN:.+]] = arith.maxsi %[[X]], %[[C0]] :
//       CHECK:   %[[SUM:.+]] = arith.addi %[[NN]], %[[C1]] overflow<nsw> :
//      SIGNED:   %[[DIV:.+]] = arith.floordivsi %[[SUM]], %[[C8]] :
//      SIGNED:   %[[REM:.+]] = arith.remsi %[[SUM]], %[[C8]] :
//      SIGNED:   %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//      SIGNED:   return %[[DIV]], %[[MOD]] :
//   INT-RANGE:   %[[DIV:.+]] = arith.divui %[[SUM]], %[[C8]] :
//   INT-RANGE:   %[[REM:.+]] = arith.remui %[[SUM]], %[[C8]] :
//   INT-RANGE:   return %[[DIV]], %[[REM]] :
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
  //       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[TID]],
  //       CHECK:   %[[REM:.+]] = arith.remsi %[[TID]],
  //       CHECK:   %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
  //       CHECK:   return %[[DIV]], %[[MOD]] :
  func.func @delinearize_gpu_thread_id_i32_stays_signed() -> (index, index) {
    %tid = gpu.thread_id x upper_bound 64
    %0:2 = affine.delinearize_index %tid into (4, 8) : index, index
    return %0#0, %0#1 : index, index
  }

  // CHECK-LABEL: @delinearize_i32_wrapping_producer
  //       CHECK:   %[[IDX:.+]] = arith.divsi
  //       CHECK:   %[[DIV:.+]] = arith.floordivsi %[[IDX]],
  //       CHECK:   %[[REM:.+]] = arith.remsi %[[IDX]],
  //       CHECK:   %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
  //       CHECK:   return %[[DIV]], %[[MOD]] :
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
//       CHECK:     %[[DIV:.+]] = arith.floordivsi %[[IDX]],
//       CHECK:     %[[REM:.+]] = arith.remsi %[[IDX]],
//       CHECK:     %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//       CHECK:     memref.store %[[DIV]],
//       CHECK:     memref.store %[[MOD]],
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
// unsigned loop bounded below INT64_MAX lowers to unsigned ops when
// `use-int-range-analysis=true`.

// CHECK-LABEL: @delinearize_unsigned_loop_dynamic_ub_stays_signed
//       CHECK:   scf.for unsigned %[[IDX:.+]] =
//       CHECK:     %[[DIV:.+]] = arith.floordivsi %[[IDX]],
//       CHECK:     %[[REM:.+]] = arith.remsi %[[IDX]],
//       CHECK:     %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//       CHECK:     memref.store %[[DIV]],
//       CHECK:     memref.store %[[MOD]],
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
//      SIGNED:     arith.floordivsi %[[IDX]], %[[C8]] :
//      SIGNED:     arith.remsi %[[IDX]], %[[C8]] :
//   INT-RANGE:     %[[DIV:.+]] = arith.divui %[[IDX]], %[[C8]] :
//   INT-RANGE:     %[[REM:.+]] = arith.remui %[[IDX]], %[[C8]] :
//   INT-RANGE:     memref.store %[[DIV]],
//   INT-RANGE:     memref.store %[[REM]],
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

// Vector linear indices are not eligible for unsigned lowering and stay on the
// signed path even when built from a non-negative scalar while integer range
// analysis is active in the same module.

// CHECK-LABEL: @delinearize_vector_from_non_negative
//       CHECK:   scf.for %[[IDX:.+]] =
//       CHECK:     %[[VEC:.+]] = vector.broadcast %[[IDX]] : index to vector<4xindex>
//       CHECK:     %[[DIV:.+]] = arith.floordivsi %[[VEC]],
//       CHECK:     %[[REM:.+]] = arith.remsi %[[VEC]],
//       CHECK:     %[[MOD:.+]] = arith.select {{.+}}, %[[REM]] :
//       CHECK:     memref.store %[[DIV]],
//       CHECK:     memref.store %[[MOD]],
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
