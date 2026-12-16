// RUN: mlir-opt %s -canonicalize="test-convergence" -split-input-file | FileCheck %s

// The old passthrough can be poison because the select overwrites every
// inactive lane.
// CHECK-LABEL: func.func @fold_select_into_maskedload(
// CHECK-SAME: %[[BASE:[^:]+]]: memref<?xf32>, %[[IDX:[^:]+]]: index,
// CHECK-SAME: %[[MASK:[^:]+]]: vector<4xi1>, %[[PASSTHROUGH:[^:]+]]: vector<4xf32>)
// CHECK-NEXT: %[[LOAD:.*]] = vector.maskedload %[[BASE]][%[[IDX]]], %[[MASK]], %[[PASSTHROUGH]] :
// CHECK-NEXT: return %[[LOAD]]
func.func @fold_select_into_maskedload(%base: memref<?xf32>, %idx: index,
    %mask: vector<4xi1>, %passthrough: vector<4xf32>) -> vector<4xf32> {
  %old_passthrough = ub.poison : vector<4xf32>
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// Sinking the load past the store would change the values of active lanes.
// CHECK-LABEL: func.func @fold_select_before_aliasing_store(
// CHECK-SAME: %[[BASE:[^:]+]]: memref<?xf32>, %[[IDX:[^:]+]]: index,
// CHECK-SAME: %[[MASK:[^:]+]]: vector<4xi1>, %{{[^:]+}}: vector<4xf32>, %[[PASSTHROUGH:[^:]+]]: vector<4xf32>)
// CHECK-NEXT: %[[LOAD:.*]] = vector.maskedload %[[BASE]][%[[IDX]]], %[[MASK]], %[[PASSTHROUGH]] alignment = 16
// CHECK-NEXT: vector.store %[[PASSTHROUGH]], %[[BASE]][%[[IDX]]]
// CHECK-NEXT: return %[[LOAD]]
func.func @fold_select_before_aliasing_store(%base: memref<?xf32>, %idx: index,
    %mask: vector<4xi1>, %old_passthrough: vector<4xf32>,
    %passthrough: vector<4xf32>) -> vector<4xf32> {
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough alignment = 16
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  vector.store %passthrough, %base[%idx] : memref<?xf32>, vector<4xf32>
  %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// The replacement passthrough is defined before entering the if.
// CHECK-LABEL: func.func @fold_select_passthrough_from_enclosing_block(
// CHECK-SAME: %[[MASK:[^:]+]]: vector<4xi1>,
// CHECK: %[[PASSTHROUGH:.*]] = arith.addf
// CHECK-NEXT: scf.if
// CHECK-NEXT: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[MASK]], %[[PASSTHROUGH]] :
// CHECK-NEXT: vector.store %[[LOAD]],
func.func @fold_select_passthrough_from_enclosing_block(%base: memref<?xf32>,
    %idx: index, %cond: i1, %mask: vector<4xi1>, %a: vector<4xf32>,
    %b: vector<4xf32>) {
  %old_passthrough = ub.poison : vector<4xf32>
  %passthrough = arith.addf %a, %b : vector<4xf32>
  scf.if %cond {
    %load = vector.maskedload %base[%idx], %mask, %old_passthrough
        : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
    %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
    vector.store %result, %base[%idx] : memref<?xf32>, vector<4xf32>
  }
  return
}

// -----

// CHECK-LABEL: func.func @fold_select_scalable_mask(
// CHECK-SAME: %[[MASK:[^:]+]]: vector<[4]xi1>,
// CHECK: %[[PASSTHROUGH:.*]] = arith.addi
// CHECK-NEXT: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[MASK]], %[[PASSTHROUGH]] :
// CHECK-NEXT: return %[[LOAD]]
func.func @fold_select_scalable_mask(%base: memref<?xi32>, %idx: index,
    %mask: vector<[4]xi1>, %a: vector<[4]xi32>,
    %b: vector<[4]xi32>) -> vector<[4]xi32> {
  %old_passthrough = ub.poison : vector<[4]xi32>
  %passthrough = arith.addi %a, %b : vector<[4]xi32>
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xi32>, vector<[4]xi1>, vector<[4]xi32> into vector<[4]xi32>
  %result = arith.select %mask, %load, %passthrough
      : vector<[4]xi1>, vector<[4]xi32>
  return %result : vector<[4]xi32>
}

// -----

// Fold even if SelectBroadcastCondition scalarizes the select's broadcast
// condition first.
// CHECK-LABEL: func.func @fold_select_broadcast_mask(
// CHECK-SAME: %[[PASSTHROUGH:[^:]+]]: vector<4xf32>) -> vector<4xf32>
// CHECK: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[PASSTHROUGH]] :
// CHECK-NEXT: return %[[LOAD]]
func.func @fold_select_broadcast_mask(%base: memref<?xf32>, %idx: index,
    %cond: i1, %old_passthrough: vector<4xf32>,
    %passthrough: vector<4xf32>) -> vector<4xf32> {
  %mask = vector.broadcast %cond : i1 to vector<4xi1>
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// Fold when the select uses the scalar condition broadcast into the load's mask.
// CHECK-LABEL: func.func @fold_select_scalar_cond_broadcast_mask(
// CHECK-SAME: %[[PASSTHROUGH:[^:]+]]: vector<4xf32>) -> vector<4xf32>
// CHECK: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[PASSTHROUGH]] :
// CHECK-NEXT: return %[[LOAD]]
func.func @fold_select_scalar_cond_broadcast_mask(%base: memref<?xf32>,
    %idx: index, %cond: i1, %old_passthrough: vector<4xf32>,
    %passthrough: vector<4xf32>) -> vector<4xf32> {
  %mask = vector.broadcast %cond : i1 to vector<4xi1>
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  %result = arith.select %cond, %load, %passthrough : vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// CHECK-LABEL: func.func @negative_fold_select_different_mask(
// CHECK-SAME: %[[MASK_LOAD:[^:]+]]: vector<4xi1>, %[[MASK_SELECT:[^:]+]]: vector<4xi1>,
// CHECK: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[MASK_LOAD]],
// CHECK: arith.select %[[MASK_SELECT]], %[[LOAD]],
func.func @negative_fold_select_different_mask(%base: memref<?xf32>, %idx: index,
    %mask_load: vector<4xi1>, %mask_select: vector<4xi1>,
    %old_passthrough: vector<4xf32>, %passthrough: vector<4xf32>) -> vector<4xf32> {
  %load = vector.maskedload %base[%idx], %mask_load, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  %result = arith.select %mask_select, %load, %passthrough
      : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// CHECK-LABEL: func.func @negative_fold_select_multiple_load_uses(
// CHECK-SAME: %[[OLD_PASSTHROUGH:[^:]+]]: vector<4xf32>,
// CHECK: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[OLD_PASSTHROUGH]] :
// CHECK-NEXT: "test.some_use"(%[[LOAD]]) : (vector<4xf32>) -> ()
// CHECK-NEXT: %[[SELECT:.*]] = arith.select {{.*}}, %[[LOAD]],
// CHECK-NEXT: return %[[SELECT]]
func.func @negative_fold_select_multiple_load_uses(%base: memref<?xf32>, %idx: index,
    %mask: vector<4xi1>, %old_passthrough: vector<4xf32>,
    %passthrough: vector<4xf32>) -> vector<4xf32> {
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  "test.some_use"(%load) : (vector<4xf32>) -> ()
  %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// The replacement passthrough is not available at the original load.
// CHECK-LABEL: func.func @negative_fold_select_late_passthrough(
// CHECK: %[[LOAD:.*]] = vector.maskedload
// CHECK: %[[PASSTHROUGH:.*]] = arith.addf
// CHECK: arith.select {{.*}}, %[[LOAD]], %[[PASSTHROUGH]]
func.func @negative_fold_select_late_passthrough(%base: memref<?xf32>, %idx: index,
    %mask: vector<4xi1>, %old_passthrough: vector<4xf32>, %a: vector<4xf32>,
    %b: vector<4xf32>) -> vector<4xf32> {
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  %passthrough = arith.addf %a, %b : vector<4xf32>
  %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// CHECK-LABEL: func.func @negative_fold_select_load_on_false_arm(
// CHECK-SAME: %[[ON_TRUE:[^:]+]]: vector<4xf32>) -> vector<4xf32>
// CHECK: %[[LOAD:.*]] = vector.maskedload
// CHECK: arith.select {{.*}}, %[[ON_TRUE]], %[[LOAD]] :
func.func @negative_fold_select_load_on_false_arm(%base: memref<?xf32>, %idx: index,
    %mask: vector<4xi1>, %old_passthrough: vector<4xf32>,
    %on_true: vector<4xf32>) -> vector<4xf32> {
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  %result = arith.select %mask, %on_true, %load
      : vector<4xi1>, vector<4xf32>
  return %result : vector<4xf32>
}

// -----

// A rewrite scoped to the if cannot modify the outer load.
// CHECK-LABEL: func.func @negative_fold_select_load_outside_rewrite_scope(
// CHECK-SAME: %[[MASK:[^:]+]]: vector<4xi1>, %[[OLD_PASSTHROUGH:[^:]+]]: vector<4xf32>, %[[PASSTHROUGH:[^:]+]]: vector<4xf32>
// CHECK: %[[LOAD:.*]] = vector.maskedload {{.*}}, %[[MASK]], %[[OLD_PASSTHROUGH]]
// CHECK: scf.if
// CHECK: %[[SELECT:.*]] = arith.select %[[MASK]], %[[LOAD]], %[[PASSTHROUGH]]
// CHECK: vector.store %[[SELECT]],
func.func @negative_fold_select_load_outside_rewrite_scope(%base: memref<?xf32>, %idx: index,
    %cond: i1, %mask: vector<4xi1>, %old_passthrough: vector<4xf32>,
    %passthrough: vector<4xf32>) {
  %load = vector.maskedload %base[%idx], %mask, %old_passthrough
      : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  scf.if %cond {
    %result = arith.select %mask, %load, %passthrough : vector<4xi1>, vector<4xf32>
    vector.store %result, %base[%idx] : memref<?xf32>, vector<4xf32>
  }
  return
}
