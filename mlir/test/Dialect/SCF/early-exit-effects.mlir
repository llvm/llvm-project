// RUN: mlir-opt %s -test-side-effects -split-input-file 2>&1 | FileCheck %s --check-prefix=EFFECTS
// RUN: mlir-opt %s -canonicalize | FileCheck %s

// Memory-effect-free exits still change control flow. Their enclosing if
// cannot be erased or speculated before its condition.
// EFFECTS: memory-effect-free = 0, trivially-dead = 0, cached-dead = 0, speculatable = 0, effects-known = 0
// CHECK-LABEL: func.func @keep_escaping_if(
// CHECK: scf.loop
// CHECK: scf.if
// CHECK: scf.break
// CHECK: test.live
func.func @keep_escaping_if(%cond: i1) {
  scf.loop token(%loop) {
    scf.if %cond {
      scf.break [%loop]
    } {test.control_effects}
    "test.live"() : () -> ()
    scf.continue [%loop]
  }
  return
}

// -----

// EFFECTS: after removing exit, cached-dead = 1
func.func @cached_exit_invalidation(%cond: i1) {
  scf.loop token(%token) {
    scf.if %cond {
      scf.break [%token] {test.exit}
    } {test.exit_invalidation}
    scf.continue [%token]
  }
  return
}

// -----

// The break escapes the if, but is consumed by the queried loop.
// EFFECTS: memory-effect-free = 1, trivially-dead = 1, cached-dead = 1, speculatable = 0, effects-known = 1
// EFFECTS: memory-effect-free = 0, trivially-dead = 0, cached-dead = 0, speculatable = 0, effects-known = 0
// CHECK-LABEL: func.func @nested_exit_consumed_by_root(
// CHECK-NEXT: return
func.func @nested_exit_consumed_by_root(%cond: i1) {
  scf.loop token(%loop) {
    scf.if %cond {
      scf.break [%loop]
    } {test.control_effects}
    scf.continue [%loop]
  } {test.control_effects}
  return
}

// -----

// A no-memory-effect propagator with no recursive effects still requires a
// full exit check. The loop consumes those exits, but the propagator does not.
// EFFECTS: memory-effect-free = 1, trivially-dead = 1, cached-dead = 1, speculatable = 0, effects-known = 1
// EFFECTS: memory-effect-free = 0, trivially-dead = 0, cached-dead = 0, speculatable = 0, effects-known = 0
// CHECK-LABEL: func.func @nonrecursive_effects_with_nested_exit(
// CHECK-NEXT: return
func.func @nonrecursive_effects_with_nested_exit(%cond: i1) {
  scf.loop token(%loop) {
    test.pure_propagates_region_exits attributes {test.control_effects} {
      scf.if %cond {
        scf.break [%loop]
      }
      scf.break [%loop]
    }
    scf.continue [%loop]
  } {test.control_effects}
  return
}
