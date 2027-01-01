// RUN: mlir-opt %s -control-flow-sink | FileCheck %s

// CHECK-LABEL: func.func @sink_if_break(
// CHECK: scf.loop
// CHECK-NEXT: %[[FIRST:.*]] = scf.if
// CHECK-NEXT: scf.break
// CHECK: %{{.*}} = scf.if
// CHECK-NEXT: scf.yield %[[FIRST]]
func.func @sink_if_break(%x: i32, %c: i1, %d: i1) -> i32 {
  %r = scf.loop token(%t) iter_args(%a = %x) : i32 -> i32 {
    %v = scf.if %c -> i32 {
      scf.break [%t] %a : i32
    } else {
      %two = arith.constant 2 : i32
      %m = arith.muli %a, %two : i32
      scf.yield %m : i32
    }
    %n = scf.if %d -> i32 {
      scf.yield %v : i32
    } else {
      scf.yield %a : i32
    }
    scf.continue [%t] %n : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @sink_if_break_into_for(
// CHECK: scf.loop
// CHECK-NEXT: %[[FIRST:.*]] = scf.if
// CHECK-NEXT: scf.break
// CHECK: scf.for
// CHECK-NEXT: arith.addi %{{.*}}, %[[FIRST]]
func.func @sink_if_break_into_for(%x: i32, %c: i1, %lb: index, %ub: index, %s: index) -> i32 {
  %r = scf.loop token(%t) iter_args(%a = %x) : i32 -> i32 {
    %v = scf.if %c -> i32 {
      scf.break [%t] %a : i32
    } else {
      scf.yield %a : i32
    }
    %n = scf.for %i = %lb to %ub step %s iter_args(%acc = %a) -> i32 {
      %s2 = arith.addi %acc, %v : i32
      scf.yield %s2 : i32
    }
    scf.continue [%t] %n : i32
  }
  return %r : i32
}
