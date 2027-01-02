// RUN: mlir-opt %s            | FileCheck %s --enable-var-scope
// RUN: mlir-opt %s | mlir-opt | FileCheck %s --enable-var-scope


// Raw syntax check (MLIR output is always pretty-printed)
// CHECK-LABEL: @omp_reverse_raw(
// CHECK-SAME: %[[tc:.+]]: i32) {
func.func @omp_reverse_raw(%tc : i32) -> () {
  // CHECK-NEXT: %canonloop = omp.new_cli
  %canonloop = "omp.new_cli" () : () -> (!omp.cli)
  // CHECK-NEXT: %reversed = omp.new_cli
  %reversed = "omp.new_cli" () : () -> (!omp.cli)
  // CHECK-NEXT: omp.canonical_loop(%canonloop) %iv : i32 in range(%[[tc]]) {
  "omp.canonical_loop" (%tc, %canonloop) ({
    ^bb0(%iv: i32):
      // CHECK: omp.terminator
      omp.terminator
  }) : (i32, !omp.cli) -> ()
  // CHECK: omp.reverse (%reversed) <- (%canonloop)
  "omp.reverse"(%reversed, %canonloop) <{operandSegmentSizes = array<i32: 1, 1>}> : (!omp.cli, !omp.cli) -> ()
  return
}


// Pretty syntax check
// CHECK-LABEL: @omp_reverse_pretty(
// CHECK-SAME: %[[tc:.+]]: i32) {
func.func @omp_reverse_pretty(%tc : i32) -> () {
  // CHECK-NEXT: %canonloop = omp.new_cli
  %canonloop = omp.new_cli
  // CHECK-NEXT: %reversed = omp.new_cli
  %reversed = omp.new_cli
  // CHECK-NEXT: omp.canonical_loop(%canonloop) %iv : i32 in range(%[[tc]]) {
  omp.canonical_loop(%canonloop) %iv : i32 in range(%tc) {
    // CHECK: omp.terminator
    omp.terminator
  }
  // CHECK: omp.reverse (%reversed) <- (%canonloop)
  omp.reverse (%reversed) <- (%canonloop)
  return
}


// Specifying the generatee for omp.reverse is optional
// CHECK-LABEL: @omp_reverse_optionalgen_pretty(
// CHECK-SAME: %[[tc:.+]]: i32) {
func.func @omp_reverse_optionalgen_pretty(%tc : i32) -> () {
  // CHECK-NEXT: %canonloop = omp.new_cli
  %canonloop = omp.new_cli
  // CHECK-NEXT: omp.canonical_loop(%canonloop) %iv : i32 in range(%[[tc]]) {
  omp.canonical_loop(%canonloop) %iv : i32 in range(%tc) {
    // CHECK: omp.terminator
    omp.terminator
  }
  // CHECK: omp.reverse <- (%canonloop)
  omp.reverse <- (%canonloop)
  return
}


// Reversing the inner loop of a nest
// CHECK-LABEL: @omp_reverse_inner_pretty(
// CHECK-SAME: %[[tc1:.+]]: i32, %[[tc2:.+]]: i32) {
func.func @omp_reverse_inner_pretty(%tc1 : i32, %tc2 : i32) -> () {
  // CHECK-NEXT: %canonloop = omp.new_cli
  %cli_outer = omp.new_cli
  // CHECK-NEXT: %canonloop_d1 = omp.new_cli
  %cli_inner = omp.new_cli
  // CHECK-NEXT: omp.canonical_loop(%canonloop) %iv : i32 in range(%[[tc1]]) {
  omp.canonical_loop(%cli_outer) %iv_outer : i32 in range(%tc1) {
    // CHECK-NEXT: omp.canonical_loop(%canonloop_d1) %iv_d1 : i32 in range(%[[tc2]]) {
    omp.canonical_loop(%cli_inner) %iv_inner : i32 in range(%tc2) {
      // CHECK: omp.terminator
      omp.terminator
    }
    // CHECK: omp.terminator
    omp.terminator
  }
  // CHECK: omp.reverse <- (%canonloop_d1)
  omp.reverse <- (%cli_inner)
  return
}


// Composition with other loop transformations
// CHECK-LABEL: @omp_reverse_composition(
// CHECK-SAME: %[[tc:.+]]: i32, %[[ts:.+]]: i32) {
func.func @omp_reverse_composition(%tc : i32, %ts : i32) -> () {
  %canonloop = omp.new_cli
  %reversed = omp.new_cli
  %grid = omp.new_cli
  %intratile = omp.new_cli
  %intratile_reversed = omp.new_cli

  // CHECK: omp.canonical_loop(%canonloop) %iv : i32 in range(%[[tc]]) {
  omp.canonical_loop(%canonloop) %iv : i32 in range(%tc) {
    // CHECK: omp.terminator
    omp.terminator
  }

  // CHECK: omp.reverse (%reversed) <- (%canonloop)
  omp.reverse (%reversed) <- (%canonloop)
  // CHECK: omp.tile (%grid1, %intratile1) <- (%reversed) sizes(%[[ts]] : i32)
  omp.tile (%grid, %intratile) <- (%reversed) sizes(%ts : i32)
  // CHECK: omp.reverse (%reversed_0) <- (%intratile1)
  omp.reverse (%intratile_reversed) <- (%intratile)
  // CHECK: omp.unroll_heuristic(%reversed_0)
  omp.unroll_heuristic(%intratile_reversed)
  // CHECK: return
  return
}
