// RUN: mlir-opt %s -pass-pipeline='builtin.module(func.func(canonicalize{test-convergence}))' -split-input-file | FileCheck %s

// CHECK-LABEL: func @fold_single_iteration_loop1(
// CHECK-SAME: %[[ARG:.*]]: index
func.func @fold_single_iteration_loop1(%arg0 : index) -> index {
  // CHECK-NOT: loop
  %0 = scf.loop token(%loop) -> index {
    scf.break [%loop] %arg0 : index
  }
  // CHECK: return %[[ARG]] : index
  return %0 : index
}

// -----

// CHECK-LABEL: func @fold_single_iteration_loop_with_propagating_control_flow
// CHECK-SAME: %[[COND:.*]]: i1, %[[VALUE:.*]]: index
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NOT: scf.loop
// CHECK: scf.if %[[COND]] {
// CHECK: scf.break [%[[TOKEN]]]
// CHECK: return %[[VALUE]] : index
func.func @fold_single_iteration_loop_with_propagating_control_flow(%cond : i1, %arg0 : index) -> index {
  %0 = scf.loop token(%outer) -> index {
    "test.live"() : () -> ()
    scf.loop token(%inner) {
      scf.if %cond {
        scf.break [%outer] %arg0 : index
      }
      scf.break [%inner]
    }
    scf.continue [%outer]
  }
  return %0 : index
}

// -----

// CHECK-LABEL: func @loop_not_combine_ifs
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: scf.if %[[COND:.*]] {
// CHECK-NEXT: "test.firstCodeTrue"
// CHECK-NEXT: scf.yield
// CHECK-NEXT: } else {
// CHECK-NEXT: "test.firstCodeFalse"
// CHECK-NEXT: scf.break [%[[TOKEN]]]
// CHECK-NEXT: }
// CHECK-NEXT: scf.if %[[COND]] {
// CHECK-NEXT: "test.secondCodeTrue"
// CHECK-NEXT: scf.yield
// CHECK-NEXT: } else {
// CHECK-NEXT: "test.secondCodeFalse"
// CHECK-NEXT: scf.continue [%[[TOKEN]]]
func.func @loop_not_combine_ifs(%arg0 : i1, %arg2: i64) {
  // Verify that we don't combine ifs when terminator mismatches
  scf.loop token(%loop) {
    %res = scf.if %arg0 -> i32 {
      %v = "test.firstCodeTrue"() : () -> i32
      scf.yield %v : i32
    } else {
      %v2 = "test.firstCodeFalse"() : () -> i32
      scf.break [%loop]
    }
    %res2 = scf.if %arg0 -> i32 {
      %v = "test.secondCodeTrue"() : () -> i32
      scf.yield %v : i32
    } else {
      %v2 = "test.secondCodeFalse"() : () -> i32
      scf.continue [%loop]
    }
    scf.continue [%loop]
  }
  return
}

// -----

// CHECK-LABEL: func @loop_not_combine_break_ifs
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: scf.if %[[COND:.*]] {
// CHECK-NEXT: "test.firstCodeTrue"
// CHECK-NEXT: scf.yield
// CHECK-NEXT: } else {
// CHECK-NEXT: "test.firstCodeFalse"
// CHECK-NEXT: scf.break [%[[TOKEN]]]
// CHECK-NEXT: }
// CHECK-NEXT: scf.if %[[COND]] {
// CHECK-NEXT: "test.secondCodeTrue"
// CHECK-NEXT: scf.yield
// CHECK-NEXT: } else {
// CHECK-NEXT: "test.secondCodeFalse"
// CHECK-NEXT: scf.break [%[[TOKEN]]]
func.func @loop_not_combine_break_ifs(%arg0 : i1, %arg2: i64) {
  // CombineIfs is yield-only, so breaking terminators remain separate.
  scf.loop token(%loop) {
    %res = scf.if %arg0 -> i32 {
      %v = "test.firstCodeTrue"() : () -> i32
      scf.yield %v : i32
    } else {
      %v2 = "test.firstCodeFalse"() : () -> i32
      scf.break [%loop]
    }
    %res2 = scf.if %arg0 -> i32 {
      %v = "test.secondCodeTrue"() : () -> i32
      scf.yield %v : i32
    } else {
      %v2 = "test.secondCodeFalse"() : () -> i32
      scf.break [%loop]
    }
    scf.continue [%loop]
  }
  return
}

// -----

// CHECK-LABEL: @do_not_merge_nested_if_with_breaking_control_flow1
func.func @do_not_merge_nested_if_with_breaking_control_flow1(%arg0: i1, %arg1: i1) {
// The outer if then terminator isn't a yield, blocking the merge.
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK-NEXT: "test.op"
// CHECK-NEXT: }
// CHECK-NEXT: scf.break [%[[TOKEN]]]
  scf.loop token(%loop) {
    scf.if %arg0 {
      scf.if %arg1 {
        "test.op"() : () -> ()
        scf.yield
      }
      scf.break [%loop]
    }
    scf.continue [%loop]
  }
  return
}

// -----

// CHECK-LABEL: @do_not_merge_nested_if_with_breaking_control_flow2
func.func @do_not_merge_nested_if_with_breaking_control_flow2(%arg0: i1, %arg1: i1) {
// The outer if else block terminator isn't a yield, blocking the merge.
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK: else
// CHECK-NEXT: scf.break [%[[TOKEN]]]
  scf.loop token(%loop) {
    scf.if %arg0 {
      scf.if %arg1 {
        "test.op"() : () -> ()
        scf.yield
      }
      scf.yield
    } else {
      scf.break [%loop]
    }
    scf.continue [%loop]
  }
  return
}

// -----

// CHECK-LABEL: @do_not_merge_nested_if_with_breaking_control_flow3
func.func @do_not_merge_nested_if_with_breaking_control_flow3(%arg0: i1, %arg1: i1) {
// The nested if then block terminator isn't a yield, blocking the merge.
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK: test.op
// CHECK-NEXT: scf.break [%[[TOKEN]]]
  scf.loop token(%loop) {
    scf.if %arg0 {
      scf.if %arg1 {
        "test.op"() : () -> ()
        scf.break [%loop]
      }
    }
    scf.continue [%loop]
  }
  return
}

// -----

// CHECK-LABEL: @do_not_merge_nested_if_with_breaking_control_flow4
func.func @do_not_merge_nested_if_with_breaking_control_flow4(%arg0: i1, %arg1: i1) {
// The nested if else block terminator isn't a yield, blocking the merge.
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK: else
// CHECK-NEXT: scf.break [%[[TOKEN]]]
  scf.loop token(%loop) {
    scf.if %arg0 {
      scf.if %arg1 {
        "test.op"() : () -> ()
      } else {
        scf.break [%loop]
      }
    }
    scf.continue [%loop]
  }
  return
}

// -----

// CHECK-LABEL: func @do_not_convert_if_to_select1
// CHECK-NOT: arith.select
func.func @do_not_convert_if_to_select1(%cond: i1, %arg0 : index, %arg1 : index) -> index {
  %loop_res  = scf.loop token(%loop) -> index {
    // Inner then terminator is not a yield, blocking transform to select.
    // CHECK: scf.if
    %0 = scf.if %cond -> index {
      scf.break [%loop] %arg0 : index
    } else {
      scf.yield %arg1 : index
    }
    scf.break [%loop] %0 : index
  }
  return %loop_res : index
}

// -----

// CHECK-LABEL: func @do_not_convert_if_to_select2
// CHECK-NOT: arith.select
func.func @do_not_convert_if_to_select2(%cond: i1, %arg0 : index, %arg1 : index) -> index {
  %loop_res  = scf.loop token(%loop) -> index {
    // Inner then terminator is not a yield, blocking transform to select.
    // CHECK: scf.if
    %0 = scf.if %cond -> index {
      scf.yield %arg0 : index
    } else {
      scf.break [%loop] %arg1 : index
    }
    scf.break [%loop] %0 : index
  }
  return %loop_res : index
}


// -----

// Verify that removing the unused results of an if with nested breaking control flow
// operation works.
// CHECK-LABEL: func @remove_unused_if_results1
func.func @remove_unused_if_results1(%cond : i1, %arg0 : index) -> index {
  // CHECK: scf.loop
  %0 = scf.loop token(%loop) -> index {
    // CHECK: %[[FOO:.*]]:3 = "test.foo"
    %foo:3 = "test.foo" () : () -> (i32, i64, index)
    // CHECK-NOT: %[[RES:.*]] = scf.if
    // CHECK: scf.if
    %res:3 = scf.if %cond -> (i32, i64, index) {
      // CHECK: scf.yield
      scf.yield %foo#0, %foo#1, %foo#2 : i32, i64, index
    } else {
      // CHECK: scf.break {{.*}} %[[FOO]]#2 : index
      scf.break [%loop] %foo#2 : index
    }
      // CHECK: "test.op"(%[[FOO]]#1)
    "test.op"(%res#1) : (i64) -> ()
    scf.continue [%loop]
  }
  return %0 : index
}

// -----

// Verify that removing the unused results of an if with nested breaking control flow
// operation works.
// CHECK-LABEL: func @simplify_if_with_breaking_controlflow_in_both_branches
func.func @simplify_if_with_breaking_controlflow_in_both_branches(%cond : i1, %cond2 : i1, %arg0 : index) -> index {
  // CHECK: scf.loop
  %0 = scf.loop token(%loop) -> index {
    // CHECK: %[[FOO:.*]] = "test.foo"
    %foo = "test.foo" () : () -> (index)
    // CHECK: scf.if
    scf.if %cond {
      // CHECK: scf.break {{.*}} %[[FOO]] : index
      scf.break [%loop] %foo : index
      // CHECK-NOT: else
    } else {
      // CHECK: %[[BAR:.*]] = "test.bar"
      %bar = "test.bar" () : () -> (index)
      // CHECK: scf.if
      scf.if %cond2 {
        // verify that this is correctly updated when inlining the parent region.
        // CHECK: scf.break {{.*}} %[[BAR]] : index
        scf.break [%loop] %bar : index
      }
      scf.continue [%loop]
    }
    // CHECK-NOT: test.op
    "test.op"() : () -> ()
    scf.continue [%loop]
  }
  return %0 : index
}

// -----

// Verify simplification when both branches have continue.
// CHECK-LABEL: func @simplify_if_with_continue_in_both_branches
func.func @simplify_if_with_continue_in_both_branches(%cond : i1, %init : i32) {
  // CHECK: scf.loop
  scf.loop token(%loop) iter_args(%arg = %init) : i32 {
    "test.live"() : () -> ()
    // CHECK: scf.if
    scf.if %cond {
      // CHECK: scf.continue [%{{.*}}]
      scf.continue [%loop] %arg : i32
    } else {
      scf.continue [%loop] %arg : i32
    }
    // The dead code after the if should be removed.
    // CHECK-NOT: test.op
    "test.op"() : () -> ()
    scf.continue [%loop] %arg : i32
  }
  return
}

// -----

// Verify simplification when both branches have break.
// CHECK-LABEL: func @simplify_if_with_break_in_both_branches
func.func @simplify_if_with_break_in_both_branches(%cond : i1) -> index {
  // CHECK: scf.loop
  %0 = scf.loop token(%loop) -> index {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: scf.if
    scf.if %cond {
      // CHECK: scf.break
      scf.break [%loop] %c0 : index
    } else {
      scf.break [%loop] %c1 : index
    }
    // Dead code after the if.
    // CHECK-NOT: test.op
    "test.op"() : () -> ()
    scf.continue [%loop]
  }
  return %0 : index
}

// -----

// A propagating if sees only one of the loop's two break predecessors. It must
// not merge loop results just because that one predecessor repeats an operand.
// The receiver can fold the first result to %x, but the second must stay distinct.
// CHECK-LABEL: func.func @preserve_distinct_loop_results(
// CHECK-SAME: %[[COND:.*]]: i1, %[[X:.*]]: i32, %[[Y:.*]]: i32
func.func @preserve_distinct_loop_results(%cond: i1, %x: i32, %y: i32) -> (i32, i32) {
  // CHECK: %[[RESULT:.*]] = scf.loop token(%[[TOKEN:.*]]) -> i32 {
  %r:2 = scf.loop token(%t) -> i32, i32 {
    // CHECK: scf.if %[[COND]] {
    scf.if %cond {
      // CHECK: scf.break [%[[TOKEN]]] %[[X]] : i32
      scf.break [%t] %x, %x : i32, i32
    }
    // CHECK: scf.break [%[[TOKEN]]] %[[Y]] : i32
    scf.break [%t] %x, %y : i32, i32
  }
  // CHECK: return %[[X]], %[[RESULT]] : i32, i32
  return %r#0, %r#1 : i32, i32
}

// -----

// CHECK-LABEL: func.func @dead_loop_result(
// CHECK-SAME: %[[COND:.*]]: i1, %[[X:.*]]: i32
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK: scf.break [%[[TOKEN]]]
// CHECK: "test.use"(%[[X]]) : (i32) -> ()
// CHECK-NEXT: scf.continue [%[[TOKEN]]]
// CHECK-NEXT: }
func.func @dead_loop_result(%c: i1, %x: i32) {
  %r = scf.loop token(%t) -> i32 {
    %v = scf.if %c -> i32 {
      scf.yield %x : i32
    } else {
      scf.break [%t] %x : i32
    }
    "test.use"(%v) : (i32) -> ()
    scf.continue [%t]
  }
  return
}

// -----

// CHECK-LABEL: func.func @dead_iter(
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK: scf.continue [%[[TOKEN]]]{{ *$}}
func.func @dead_iter(%c: i1, %x: i32) {
  scf.loop token(%t) iter_args(%a = %x) : i32 {
    "test.live"() : () -> ()
    scf.if %c {
      scf.continue [%t] %x : i32
    }
    scf.break [%t]
  }
  return
}

// -----

// CHECK-LABEL: func.func @const_if_continue(
// CHECK: scf.loop token(%[[TOKEN:[^ )]+]])
// CHECK: scf.if %{{.*}} {
// CHECK: scf.continue [%[[TOKEN]]] %{{.*}} : i32
func.func @const_if_continue(%init: i32) -> i32 {
  %r = scf.loop token(%t) iter_args(%a = %init) : i32 -> i32 {
    %true = arith.constant true
    %one = arith.constant 1 : i32
    %b = arith.addi %a, %one : i32
    scf.if %true {
      scf.continue [%t] %b : i32
    }
    "test.side_effect"() : () -> ()
    scf.break [%t] %a : i32
  }
  return %r : i32
}

// -----

// CHECK-LABEL: func.func @const_if_break(
// CHECK: scf.loop token(%[[TOKEN:[^ )]+]])
// CHECK: scf.if %{{.*}} {
// CHECK: scf.break [%[[TOKEN]]] %{{.*}} : i32
func.func @const_if_break(%init: i32) -> i32 {
  %r = scf.loop token(%t) iter_args(%a = %init) : i32 -> i32 {
    %true = arith.constant true
    %one = arith.constant 1 : i32
    %b = arith.addi %a, %one : i32
    scf.if %true {
      scf.break [%t] %b : i32
    }
    "test.side_effect"() : () -> ()
    scf.continue [%t] %a : i32
  }
  return %r : i32
}

// -----

// CHECK-LABEL: func.func @const_if_continue0(
// CHECK: scf.loop token(%[[TOKEN:[^ )]+]])
// CHECK: scf.if %{{.*}} {
// CHECK: scf.continue [%[[TOKEN]]]
func.func @const_if_continue0() {
  scf.loop token(%t) {
    %true = arith.constant true
    scf.if %true {
      "test.a"() : () -> ()
      scf.continue [%t]
    }
    "test.b"() : () -> ()
    scf.break [%t]
  }
  return
}

// -----

// CHECK-LABEL: func.func @const_if_break0(
// CHECK: scf.loop token(%[[TOKEN:[^ )]+]])
// CHECK: scf.if %{{.*}} {
// CHECK: scf.break [%[[TOKEN]]]
func.func @const_if_break0() {
  scf.loop token(%t) {
    %true = arith.constant true
    scf.if %true {
      "test.a"() : () -> ()
      scf.break [%t]
    }
    "test.b"() : () -> ()
    scf.continue [%t]
  }
  return
}

// -----

// CHECK-LABEL: func.func @fold_iter_arg_to_init(
// CHECK-SAME: %[[INIT:.*]]: i32
// CHECK-NOT: scf.loop
// CHECK: return %[[INIT]] : i32
func.func @fold_iter_arg_to_init(%init: i32) -> i32 {
  %result = scf.loop token(%token) iter_args(%arg = %init) : i32 -> i32 {
    scf.break [%token] %arg : i32
  }
  return %result : i32
}

// -----

// CHECK-LABEL: func.func @both_break_with_results(
// CHECK: scf.loop
// CHECK: scf.if
// CHECK: scf.break
// CHECK-NOT: test.dead
// CHECK: return
func.func @both_break_with_results(%cond: i1, %x: index) -> index {
  %result = scf.loop token(%token) -> index {
    "test.live"() : () -> ()
    %r = scf.if %cond -> index {
      scf.break [%token] %x : index
    } else {
      scf.break [%token] %x : index
    }
    "test.dead"(%r) : (index) -> ()
    scf.break [%token] %r : index
  }
  return %result : index
}

// -----

// Following an ancestor input's partial predecessor mapping is also unsound
// when the starting input belongs to this if. Its result is the current iter
// arg, not the next-iteration value forwarded by the continue in the else.
// CHECK-LABEL: func.func @transitive_successor_input_ownership(
// CHECK-SAME: %[[COND:.*]]: i1, %[[INIT:.*]]: i32, %[[NEXT:.*]]: i32
func.func @transitive_successor_input_ownership(%cond: i1, %init: i32, %next: i32) {
  // CHECK: scf.loop token(%[[TOKEN:.*]]) iter_args(%[[ARG:.*]] = %[[INIT]]) : i32 {
  scf.loop token(%token) iter_args(%arg = %init) : i32 {
    %r = scf.if %cond -> i32 {
      scf.yield %arg : i32
    } else {
      // CHECK: scf.continue [%[[TOKEN]]] %[[NEXT]] : i32
      scf.continue [%token] %next : i32
    }
    // CHECK: "test.use"(%[[ARG]]) : (i32) -> ()
    "test.use"(%r) : (i32) -> ()
    scf.break [%token]
  }
  return
}

// -----

// Ordinary yielding ifs still canonicalize inside a loop with early exits.
// CHECK-LABEL: func.func @ordinary_if_canonicalizations(
// CHECK-SAME: %[[COND:.*]]: i1, %[[X:.*]]: i32, %[[Y:.*]]: i32
// CHECK: scf.loop
// CHECK-NOT: scf.if
// CHECK: "test.live"()
// CHECK-NOT: test.dead
// CHECK: %[[SELECT:.*]] = arith.select %[[COND]], %[[X]], %[[Y]] : i32
// CHECK: "test.use"(%[[SELECT]])
// CHECK: scf.if %[[COND]]
func.func @ordinary_if_canonicalizations(%cond: i1, %x: i32, %y: i32) {
  scf.loop token(%token) {
    %true = arith.constant true
    scf.if %true {
      "test.live"() : () -> ()
    } else {
      "test.dead"() : () -> ()
    }
    %v = scf.if %cond -> i32 {
      scf.yield %x : i32
    } else {
      scf.yield %y : i32
    }
    "test.use"(%v) : (i32) -> ()
    scf.if %cond {
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// -----

// The final break does not make this a single-iteration loop: the nested
// continue can re-enter it.
// CHECK-LABEL: func.func @nested_continue_prevents_trivial_loop(
// CHECK: scf.loop token(%[[TOKEN:.*]]) {
// CHECK-NEXT: "test.live"()
// CHECK-NEXT: scf.if %{{.*}} {
// CHECK-NEXT: scf.continue [%[[TOKEN]]]
// CHECK: scf.break [%[[TOKEN]]]
func.func @nested_continue_prevents_trivial_loop(%cond: i1) {
  scf.loop token(%token) {
    "test.live"() : () -> ()
    scf.if %cond {
      scf.continue [%token]
    }
    scf.break [%token]
  }
  return
}

// -----

// This loop can execute multiple iterations, so folding must follow the
// unchanged continue payload and the nested break's result mapping.
// CHECK-LABEL: func.func @fold_invariant_iter_arg(
// CHECK-SAME: %[[INIT:.*]]: i32, %[[COND:.*]]: i1
// CHECK: scf.loop token(%[[LOOP:.*]]) {
// CHECK: "test.use"(%[[INIT]])
// CHECK: scf.if %[[COND]] {
// CHECK: scf.break [%[[LOOP]]]
// CHECK-NEXT: }
// CHECK-NEXT: scf.continue [%[[LOOP]]]
// CHECK-NEXT: }
// CHECK: return %[[INIT]] : i32
func.func @fold_invariant_iter_arg(%init: i32, %cond: i1) -> i32 {
  %result = scf.loop token(%loop) iter_args(%arg = %init) : i32 -> i32 {
    "test.use"(%arg) : (i32) -> ()
    scf.if %cond {
      scf.break [%loop] %arg : i32
    }
    scf.continue [%loop] %arg : i32
  }
  return %result : i32
}

// -----

// CHECK-LABEL: func.func @break_targets_outer_loop(
// CHECK: scf.loop token(%[[OUTER:.*]])
// CHECK-NEXT: scf.loop token
// CHECK-NEXT: "test.live"()
// CHECK-NEXT: scf.break [%[[OUTER]]]
func.func @break_targets_outer_loop() {
  scf.loop token(%o) {
    scf.loop token(%i) {
      "test.live"() : () -> ()
      scf.break [%o]
    }
    scf.continue [%o]
  }
  return
}

// -----

// A nested break payload is not in scope at the loop result's uses.
// CHECK-LABEL: func.func @break_payload_defined_in_if(
// CHECK: %[[RESULT:.*]] = scf.loop
// CHECK: scf.if
// CHECK: %[[PAYLOAD:.*]] = arith.addi
// CHECK: scf.break [%{{.*}}] %[[PAYLOAD]] : i32
// CHECK: return %[[RESULT]] : i32
func.func @break_payload_defined_in_if(%cond: i1, %init: i32) -> i32 {
  %r = scf.loop token(%loop) iter_args(%arg = %init) : i32 -> i32 {
    scf.if %cond {
      %payload = arith.addi %arg, %arg : i32
      scf.break [%loop] %payload : i32
    }
    scf.continue [%loop] %arg : i32
  }
  return %r : i32
}

// -----

// An inner receiver's block argument is also nested inside the outer loop.
// CHECK-LABEL: func.func @break_payload_inner_loop_arg(
// CHECK: %[[RESULT:.*]] = scf.loop
// CHECK: scf.loop token(%{{.*}}) iter_args(%[[ARG:.*]] =
// CHECK: scf.break [%{{.*}}] %[[ARG]] : i32
// CHECK: return %[[RESULT]] : i32
func.func @break_payload_inner_loop_arg(%cond: i1, %init: i32) -> i32 {
  %r = scf.loop token(%outer) -> i32 {
    scf.loop token(%inner) iter_args(%arg = %init) : i32 {
      scf.if %cond {
        scf.break [%outer] %arg : i32
      }
      %next = arith.addi %arg, %arg : i32
      scf.continue [%inner] %next : i32
    }
    scf.continue [%outer]
  }
  return %r : i32
}

// -----

// CHECK-LABEL: func.func @break_payload_two_results(
// CHECK: %[[RESULT:.*]]:2 = scf.loop
// CHECK: scf.if
// CHECK: %[[A:.*]] = arith.addi
// CHECK: %[[B:.*]] = arith.muli
// CHECK: scf.break [%{{.*}}] %[[A]], %[[B]] : i32, i32
// CHECK: return %[[RESULT]]#0, %[[RESULT]]#1 : i32, i32
func.func @break_payload_two_results(%cond: i1, %init: i32) -> (i32, i32) {
  %r:2 = scf.loop token(%loop) iter_args(%arg = %init) : i32 -> i32, i32 {
    scf.if %cond {
      %a = arith.addi %arg, %arg : i32
      %b = arith.muli %arg, %arg : i32
      scf.break [%loop] %a, %b : i32, i32
    }
    scf.continue [%loop] %arg : i32
  }
  return %r#0, %r#1 : i32, i32
}

// -----

// Replacing boolean yields with the condition must tolerate an exiting branch.
// CHECK-LABEL: func.func @boolean_yield_and_break(
// CHECK: scf.if
// CHECK: scf.break
// CHECK: return
func.func @boolean_yield_and_break(%cond: i1) -> i1 {
  %r = scf.loop token(%loop) -> i1 {
    %v = scf.if %cond -> i1 {
      %true = arith.constant true
      scf.yield %true : i1
    } else {
      %false = arith.constant false
      scf.break [%loop] %false : i1
    }
    scf.break [%loop] %v : i1
  }
  return %r : i1
}

// -----

// Effect-free nontermination can be erased by canonicalization.
// CHECK-LABEL: func.func @erase_unused_infinite_loop(
// CHECK-NEXT: return
func.func @erase_unused_infinite_loop() {
  scf.loop token(%loop) {
    scf.continue [%loop]
  }
  return
}

// -----

// Adjacent ifs with the same condition are not combined when a branch exits
// the loop: there is no yield to merge.
// CHECK-LABEL: func.func @combine_ifs_then_exit(
// CHECK: scf.if %[[C:.*]] {
// CHECK: scf.break
// CHECK: scf.if %[[C]] {
// CHECK: "test.use"
func.func @combine_ifs_then_exit(%c: i1) {
  scf.loop token(%t) {
    scf.if %c {
      scf.break [%t]
    }
    scf.if %c {
      "test.use"() : () -> ()
    }
    scf.continue [%t]
  }
  return
}

// -----

// Same, with the exit in the second if.
// CHECK-LABEL: func.func @combine_ifs_next_then_exit(
// CHECK: scf.if %[[C:.*]] {
// CHECK: "test.use"
// CHECK: scf.if %[[C]] {
// CHECK: scf.break
func.func @combine_ifs_next_then_exit(%c: i1) {
  scf.loop token(%t) {
    scf.if %c {
      "test.use"() : () -> ()
    }
    scf.if %c {
      scf.break [%t]
    }
    scf.continue [%t]
  }
  return
}
