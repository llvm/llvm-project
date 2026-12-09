// RUN: mlir-opt %s -remove-dead-values | FileCheck %s

// CHECK-LABEL: func.func @if_break_rdv(
// CHECK-SAME: %[[INIT:.*]]: i32, %[[COND:.*]]: i1
// CHECK: %[[RESULT:.*]] = scf.loop token(%[[TOKEN:.*]]) iter_args(%[[ARG:.*]] = %[[INIT]]) : i32 -> i32 {
// CHECK: scf.if %[[COND]] {
// CHECK-NEXT: scf.break [%[[TOKEN]]] %[[ARG]] : i32
// CHECK: scf.continue [%[[TOKEN]]] %{{.*}} : i32
// CHECK: return %[[RESULT]] : i32
func.func @if_break_rdv(%x: i32, %c: i1) -> i32 {
  %r = scf.loop token(%t) iter_args(%a = %x) : i32 -> i32 {
    scf.if %c {
      scf.break [%t] %a : i32
    }
    %one = arith.constant 1 : i32
    %n = arith.addi %a, %one : i32
    scf.continue [%t] %n : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @if_break_rdv_dead_result(
// CHECK-SAME: %[[INIT:.*]]: i32, %[[COND:.*]]: i1
// CHECK: scf.loop token(%[[TOKEN:.*]]) iter_args(%[[ARG:.*]] = %[[INIT]]) : i32 {
// CHECK: scf.if %[[COND]] {
// CHECK: scf.break [%[[TOKEN]]]{{$}}
// CHECK: "test.side_effect"(%[[NEXT:.*]]) : (i32) -> ()
// CHECK: scf.continue [%[[TOKEN]]] %[[NEXT]] : i32
// CHECK: return
func.func @if_break_rdv_dead_result(%x: i32, %c: i1) {
  %r = scf.loop token(%t) iter_args(%a = %x) : i32 -> i32 {
    scf.if %c {
      scf.break [%t] %a : i32
    }
    %one = arith.constant 1 : i32
    %n = arith.addi %a, %one : i32
    "test.side_effect"(%n) : (i32) -> ()
    scf.continue [%t] %n : i32
  }
  return
}
