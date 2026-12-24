// RUN: mlir-opt %s -cse | FileCheck %s --check-prefix=CSE
// RUN: mlir-opt %s -test-side-effects -split-input-file 2>&1 | FileCheck %s --check-prefix=EFFECTS

// Query the receiver first, populating the memory-effects cache for the if.
// Its exits are contained by the receiver, but escape when querying the if
// itself. A cached memory-effects summary must not hide that control flow.
// EFFECTS: memory-effect-free = 1, trivially-dead = 1, cached-dead = 1, speculatable = 0
// EFFECTS: memory-effect-free = 0, trivially-dead = 0, cached-dead = 0, speculatable = 0
func.func @query_receiver_before_propagator(%cond: i1) {
  scf.loop token(%token) {
    scf.if %cond {
      scf.break [%token]
    } {test.control_effects}
    scf.continue [%token]
  } {test.control_effects}
  return
}

// -----

// Nested exits are consumed by each loop, so identical loops can be CSE'd.
// CSE-LABEL: func.func @cse_nested_break_loops(
// CSE: %[[RESULT:.*]] = scf.loop
// CSE: scf.if
// CSE: scf.break
// CSE-NOT: scf.loop
// CSE: return %[[RESULT]], %[[RESULT]] : i32, i32
func.func @cse_nested_break_loops(%cond: i1, %x: i32) -> (i32, i32) {
  %a = scf.loop token(%first) -> i32 {
    scf.if %cond {
      scf.break [%first] %x : i32
    }
    scf.continue [%first]
  }
  %b = scf.loop token(%second) -> i32 {
    scf.if %cond {
      scf.break [%second] %x : i32
    }
    scf.continue [%second]
  }
  return %a, %b : i32, i32
}
