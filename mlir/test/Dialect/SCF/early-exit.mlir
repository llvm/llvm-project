// RUN: mlir-opt %s -emit-bytecode | mlir-opt | FileCheck %s --check-prefix=BYTECODE
// RUN: mlir-opt --print-region-branch-op-interface %s --split-input-file | FileCheck %s
// RUN: mlir-opt %s --mlir-print-debuginfo --mlir-print-op-generic --split-input-file  | mlir-opt --print-region-branch-op-interface --split-input-file  | FileCheck %s


func.func @loop_break(%cond : i1) {
  // CHECK: Found RegionBranchOpInterface operation: scf.loop {{.*}} {...} loc("loop1")
  // CHECK:  - Successor is region #0
  // CHECK:  - Found 2 predecessor(s)
  // CHECK:    - Predecessor is scf.break {{.*}} loc("break1")
  // CHECK:    - Predecessor is scf.continue
   scf.loop token(%loop) {
     scf.if %cond {
       scf.break [%loop] loc("break1")
     }
     scf.continue [%loop]
   } loc("loop1")
   return
}

// -----

func.func @loop_continue(%cond1 : i1, %cond2 : i1) {
  // CHECK: Found RegionBranchOpInterface operation: scf.loop {{.*}} {...} loc("loop2")
  // CHECK:  - Successor is region #0
  // CHECK:  - Found 2 predecessor(s)
  // CHECK:    - Predecessor is scf.break {{.*}} loc("break2")
  // CHECK:    - Predecessor is scf.continue
   scf.loop token(%outer) {
    // CHECK: Found RegionBranchOpInterface operation: scf.loop {{.*}} {...} loc("loop3")
    // CHECK:  - Successor is region #0
    // CHECK:  - Found 2 predecessor(s)
    // CHECK:    - Predecessor is scf.continue {{.*}} loc("continue1")
    // CHECK:    - Predecessor is scf.continue
     scf.loop token(%inner) {
       scf.if %cond1 {
         scf.continue [%inner] loc("continue1")
       }
       scf.if %cond2 {
         scf.break [%outer] loc("break2")
       }
       scf.continue [%inner]
     } loc("loop3")
     scf.continue [%outer]
   } loc("loop2")
   return
}

// -----

// CHECK-LABEL: func @loop_with_results(
// CHECK-SAME: %[[VALUE:.*]]: f32
// CHECK: %[[RESULT:.*]] = scf.loop token(%[[TOKEN:.*]]) -> f32 {
// CHECK: scf.break [%[[TOKEN]]] %[[VALUE]] : f32
// CHECK: return %[[RESULT]] : f32
func.func @loop_with_results(%value : f32) -> f32 {
 %result = scf.loop token(%loop) -> f32 {
   scf.break [%loop] %value : f32
 }
 return %result : f32
}

// -----

// CHECK-LABEL: func @loop_continue_iterargs(
// CHECK-SAME: %[[INIT:.*]]: i32
// CHECK: scf.loop token(%[[TOKEN:.*]]) iter_args(%[[ARG:.*]] = %[[INIT]]) : i32 {
// CHECK: scf.continue [%[[TOKEN]]] %[[ARG]] : i32
func.func @loop_continue_iterargs(%init : i32) {
 scf.loop token(%loop) iter_args(%next = %init) : i32 {
   scf.continue [%loop] %next : i32
 }
 return
}

// -----

// Every continue is explicit, including one that targets an outer loop.
// BYTECODE-LABEL: func.func @continue_outer_from_inner(
// BYTECODE: scf.loop token(%[[OUTER:.*]]) {
// BYTECODE: scf.loop token(%[[INNER:.*]]) {
// BYTECODE-NEXT: scf.continue [%[[OUTER]]]
// BYTECODE-NEXT: }
// CHECK-LABEL: func @continue_outer_from_inner
func.func @continue_outer_from_inner() {
  // CHECK: scf.loop token(%[[OUTER:.*]]) {
  scf.loop token(%outer) {
    // CHECK: scf.loop token(%[[INNER:.*]]) {
    scf.loop token(%inner) {
      // CHECK: scf.continue [%[[OUTER]]]
      scf.continue [%outer]
    }
    scf.continue [%outer]
  }
  return
}

// -----

// CHECK-LABEL: func @iter_args_and_results(
// CHECK-SAME: %[[INIT:.*]]: i32, %[[COND:.*]]: i1
// CHECK: %[[RESULT:.*]] = scf.loop token(%[[TOKEN:.*]]) iter_args(%[[ARG:.*]] = %[[INIT]]) : i32 -> i32 {
// CHECK: scf.if %[[COND]] {
// CHECK: scf.break [%[[TOKEN]]] %[[ARG]] : i32
// CHECK: scf.continue [%[[TOKEN]]] %[[ARG]] : i32
// CHECK: return %[[RESULT]] : i32
func.func @iter_args_and_results(%init: i32, %cond: i1) -> i32 {
  %r = scf.loop token(%token) iter_args(%arg = %init) : i32 -> i32 {
    scf.if %cond {
      scf.break [%token] %arg : i32
    }
    scf.continue [%token] %arg : i32
  }
  return %r : i32
}

// -----

// Dialect-defined propagators may host SCF loop exits.
// CHECK-LABEL: func @break_through_dialect_op(
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK: test.propagates_region_exits
// CHECK: scf.break [%[[TOKEN]]]
func.func @break_through_dialect_op() {
  scf.loop token(%token) {
    test.propagates_region_exits {
      scf.break [%token]
    }
    scf.break [%token]
  }
  return
}

// -----

// BYTECODE-LABEL: func.func @distinct_iter_and_result_types(
// BYTECODE: %[[RESULT:.*]]:2 = scf.loop token(%[[TOKEN:.*]]) iter_args(%{{.*}} = %{{.*}}) : i32 -> f32, index {
// BYTECODE-NEXT: scf.break [%[[TOKEN]]] %{{.*}}, %{{.*}} : f32, index
// BYTECODE: return %[[RESULT]]#0, %[[RESULT]]#1 : f32, index
// The loop-carried types and the result types are independent. This also
// exercises the iter_args parser's optional arrow branch on round-trip.
func.func @distinct_iter_and_result_types(%x: i32, %f: f32, %i: index) -> (f32, index) {
  %r:2 = scf.loop token(%l) iter_args(%a = %x) : i32 -> f32, index {
    scf.break [%l] %f, %i : f32, index
  }
  return %r#0, %r#1 : f32, index
}
// CHECK: Found RegionBranchOpInterface operation: %{{.*}}:2 = scf.loop token
// CHECK: Terminator scf.break successor owner: scf.loop inputs: 2
