// RUN: mlir-opt %s -canonicalize="region-simplify=disabled test-convergence enable-patterns=SimplifyIfWithRegionExitsInBothBranches" | FileCheck %s

// The if result has a use in a successor block, which is unreachable at run
// time but must remain valid while canonicalizing the enclosing propagator.
// CHECK-LABEL: func.func @both_break_with_cross_block_use(
// CHECK: %[[RESULT:.*]] = scf.if
// CHECK: } else {
// CHECK: cf.br
// CHECK: "test.use"(%[[RESULT]])
func.func @both_break_with_cross_block_use(%cond: i1, %x: i32) {
  scf.loop token(%token) {
    test.propagates_region_exits {
      %result = scf.if %cond -> i32 {
        scf.break [%token]
      } else {
        scf.break [%token]
      }
      cf.br ^next
    ^next:
      "test.use"(%result) : (i32) -> ()
      "test.return"() : () -> ()
    }
    scf.continue [%token]
  }
  return
}

// CHECK-LABEL: func.func @trailing_cross_block_use(
// CHECK: scf.if
// CHECK: } else {
// CHECK: %[[TAIL:.*]] = "test.op"()
// CHECK: cf.br
// CHECK: "test.use"(%[[TAIL]])
func.func @trailing_cross_block_use(%cond: i1, %x: i32) {
  scf.loop token(%token) {
    test.propagates_region_exits {
      scf.if %cond {
        scf.break [%token]
      } else {
        scf.break [%token]
      }
      %v = "test.op"() : () -> i32
      cf.br ^next
    ^next:
      "test.use"(%v) : (i32) -> ()
      "test.return"() : () -> ()
    }
    scf.continue [%token]
  }
  return
}
