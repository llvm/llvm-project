// RUN: mlir-opt %s -control-flow-sink | FileCheck %s

// Cross-lane ops depend on the set of active lanes. Sinking them into a
// conditionally-executed region changes that set, so they must stay outside.

// CHECK-LABEL: func.func @ballot_not_sunk
// CHECK-NEXT: %[[B:.*]] = gpu.ballot
// CHECK-NEXT: %[[R:.*]] = scf.if
func.func @ballot_not_sunk(%cond: i1, %pred: i1) -> i32 {
  %b = gpu.ballot %pred : i32
  %r = scf.if %cond -> (i32) {
    %z = arith.constant 1 : i32
    %s = arith.addi %b, %z : i32
    scf.yield %s : i32
  } else {
    %z2 = arith.constant 2 : i32
    scf.yield %z2 : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @shuffle_not_sunk
// CHECK: %[[S:.*]], %{{.*}} = gpu.shuffle
// CHECK: %[[R:.*]] = scf.if
func.func @shuffle_not_sunk(%cond: i1) -> i32 {
  %v = arith.constant 1 : i32
  %off = arith.constant 1 : i32
  %w = arith.constant 32 : i32
  %s, %unused = gpu.shuffle xor %v, %off, %w : i32
  %r = scf.if %cond -> (i32) {
    %z = arith.constant 1 : i32
    %a = arith.addi %s, %z : i32
    scf.yield %a : i32
  } else {
    %z2 = arith.constant 2 : i32
    scf.yield %z2 : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @subgroup_reduce_not_sunk
// CHECK-NEXT: %[[S:.*]] = gpu.subgroup_reduce
// CHECK-NEXT: %[[R:.*]] = scf.if
func.func @subgroup_reduce_not_sunk(%cond: i1, %x: i32) -> i32 {
  %s = gpu.subgroup_reduce add %x : (i32) -> i32
  %r = scf.if %cond -> (i32) {
    %z = arith.constant 1 : i32
    %a = arith.addi %s, %z : i32
    scf.yield %a : i32
  } else {
    %z2 = arith.constant 2 : i32
    scf.yield %z2 : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @rotate_not_sunk
// CHECK-NEXT: %[[S:.*]], %{{.*}} = gpu.rotate
// CHECK-NEXT: %[[R:.*]] = scf.if
func.func @rotate_not_sunk(%cond: i1, %v: i32) -> i32 {
  %s, %valid = gpu.rotate %v, 4, 16 : i32
  %r = scf.if %cond -> (i32) {
    %z = arith.constant 1 : i32
    %a = arith.addi %s, %z : i32
    scf.yield %a : i32
  } else {
    %z2 = arith.constant 2 : i32
    scf.yield %z2 : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @subgroup_mma_compute_not_sunk
// CHECK-NEXT: %[[D:.*]] = gpu.subgroup_mma_compute
// CHECK-NEXT: %[[R:.*]] = scf.if
func.func @subgroup_mma_compute_not_sunk(
    %cond: i1, %a: !gpu.mma_matrix<16x16xf16, "AOp">,
    %b: !gpu.mma_matrix<16x16xf16, "BOp">,
    %c: !gpu.mma_matrix<16x16xf32, "COp">) -> !gpu.mma_matrix<16x16xf32, "COp"> {
  %d = gpu.subgroup_mma_compute %a, %b, %c : !gpu.mma_matrix<16x16xf16, "AOp">, !gpu.mma_matrix<16x16xf16, "BOp"> -> !gpu.mma_matrix<16x16xf32, "COp">
  %r = scf.if %cond -> (!gpu.mma_matrix<16x16xf32, "COp">) {
    scf.yield %d : !gpu.mma_matrix<16x16xf32, "COp">
  } else {
    scf.yield %c : !gpu.mma_matrix<16x16xf32, "COp">
  }
  return %r : !gpu.mma_matrix<16x16xf32, "COp">
}

// Positive control: a speculatable op keeps sinking.
// CHECK-LABEL: func.func @arith_addi_still_sunk
// CHECK-NEXT: %[[R:.*]] = scf.if
// CHECK-NEXT: %[[C:.*]] = arith.constant 1 : i32
// CHECK-NEXT: %{{.*}} = arith.addi %{{.*}}, %[[C]]
func.func @arith_addi_still_sunk(%cond: i1, %a: i32) -> i32 {
  %c = arith.constant 1 : i32
  %s = arith.addi %a, %c : i32
  %r = scf.if %cond -> (i32) {
    %z = arith.constant 2 : i32
    %u = arith.addi %s, %z : i32
    scf.yield %u : i32
  } else {
    scf.yield %a : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @warp_execute_on_lane_0_not_sunk
// CHECK-NEXT: %[[W:.*]] = gpu.warp_execute_on_lane_0
// CHECK: %[[R:.*]] = scf.if
func.func @warp_execute_on_lane_0_not_sunk(%cond: i1, %laneid: index) -> index {
  %w = gpu.warp_execute_on_lane_0(%laneid)[32] -> (index) {
    %c = arith.constant 1 : index
    gpu.yield %c : index
  }
  %r = scf.if %cond -> (index) {
    %z = arith.constant 2 : index
    %a = arith.addi %w, %z : index
    scf.yield %a : index
  } else {
    %c0 = arith.constant 0 : index
    scf.yield %c0 : index
  }
  return %r : index
}
