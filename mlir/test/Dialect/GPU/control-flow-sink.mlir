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
