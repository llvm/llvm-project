// RUN: mlir-opt -convert-scf-to-cf -split-input-file %s | FileCheck %s
// RUN: mlir-opt -convert-scf-to-cf="allow-pattern-rollback=false" -split-input-file %s | FileCheck %s


// CHECK-LABEL: func.func @loop_break(
// CHECK-SAME: %[[COND:.*]]: i1
func.func @loop_break(%cond : i1) {
  // CHECK: test.op1
  "test.op1"() : () -> ()
  // CHECK-NEXT: cf.br ^[[LOOP:bb[0-9]+]]
  // CHECK-NEXT: ^[[LOOP]]:
  scf.loop token(%loop) {
    // CHECK-NEXT: test.op2
    "test.op2"() : () -> ()
    // CHECK-NEXT: cf.cond_br %[[COND]], ^[[THEN:bb[0-9]+]], ^[[AFTER_IF:bb[0-9]+]]
    // CHECK-NEXT: ^[[THEN]]:
    scf.if %cond {
      // CHECK-NEXT: test.op3
      "test.op3"() : () -> ()
      // CHECK-NEXT: cf.br ^[[EXIT:bb[0-9]+]]
      scf.break [%loop] loc("break1")
    }
    // CHECK-NEXT: ^[[AFTER_IF]]:
    // CHECK-NEXT: test.op3
    "test.op3"() : () -> ()
    // CHECK-NEXT: cf.br ^[[LOOP]]
    scf.continue [%loop]
  } loc("loop1")
  // CHECK-NEXT: ^[[EXIT]]:
  // CHECK-NEXT: test.op4
  "test.op4"() : () -> ()
  // CHECK-NEXT: return
  return
}

// -----

// Bug regression test: IfLowering was using thenTerminator instead
// of elseTerminator, causing the else block's scf.yield to not be replaced with
// a cf.branch when the then-branch has a scf.break.
// CHECK-LABEL: func @if_break_then_yield_else(
// CHECK-SAME: %[[COND:.*]]: i1
func.func @if_break_then_yield_else(%cond : i1) {
  // CHECK: cf.br ^[[LOOP:.*]]
  scf.loop token(%loop) {
    // CHECK: ^[[LOOP]]:
    // CHECK: cf.cond_br %[[COND]], ^[[THEN:.*]], ^[[ELSE:.*]]
    scf.if %cond {
      // CHECK: ^[[THEN]]:
      // CHECK-NEXT: cf.br ^[[EXIT:.*]]
      scf.break [%loop]
    } else {
      // CHECK: ^[[ELSE]]:
      // CHECK-NEXT: cf.br ^[[AFTER_IF:.*]]
    }
    // CHECK: ^[[AFTER_IF]]:
    // CHECK-NEXT: cf.br ^[[LOOP]]
    scf.continue [%loop]
  }
  // CHECK: ^[[EXIT]]:
  // CHECK-NEXT: return
  return
}

// -----

// CHECK-LABEL: func @nested_loops_and_ifs(
// CHECK-SAME: %[[COND1:.*]]: i1,
// CHECK-SAME: %[[COND2:.*]]: i1
func.func @nested_loops_and_ifs(%cond1 : i1, %cond2 : i1) {
  // CHECK: test.op1
   "test.op1"() : () -> ()
  // CHECK-NEXT: cf.br ^[[OUTER_LOOP_ENTRY:.*]]
   scf.loop token(%outer) {
  // CHECK-NEXT: ^[[OUTER_LOOP_ENTRY]]:
  // CHECK-NEXT: cf.cond_br %[[COND1]], ^[[IF1_THEN_BLOCK:.*]], ^[[IF1_EXIT:.*]]
     scf.if %cond1 {
  // CHECK-NEXT: ^[[IF1_THEN_BLOCK]]:
  // CHECK-NEXT: test.op2
       "test.op2"() : () -> ()
  // CHECK-NEXT: cf.br ^[[INNER_LOOP_ENTRY:.*]]
       scf.loop token(%inner) {
  // CHECK-NEXT: ^[[INNER_LOOP_ENTRY]]:
  // CHECK-NEXT: test.op3
         "test.op3"() : () -> ()
  // CHECK-NEXT: cf.cond_br %[[COND1]], ^[[IF2_THEN_BLOCK:.*]], ^[[IF2_EXIT:.*]]
         scf.if %cond1 {
  // CHECK-NEXT: ^[[IF2_THEN_BLOCK]]:
  // CHECK-NEXT: test.op4
           "test.op4"() : () -> ()
  // CHECK-NEXT: cf.br ^[[INNER_LOOP_ENTRY]]
           scf.continue [%inner] loc("continue1")
         }
  // CHECK-NEXT: ^[[IF2_EXIT]]:
  // CHECK-NEXT: test.op5
         "test.op5"() : () -> ()
  // CHECK-NEXT: cf.cond_br %[[COND2]], ^[[IF3_THEN_BLOCK:.*]], ^[[IF3_EXIT:.*]]
         scf.if %cond2 {
  // CHECK-NEXT: ^[[IF3_THEN_BLOCK]]:
  // CHECK-NEXT: test.op6
           "test.op6"() : () -> ()
  // CHECK-NEXT: cf.br ^[[FUNC_EXIT:.*]]
           scf.break [%outer] loc("break2")
         }
  // CHECK-NEXT: ^[[IF3_EXIT]]:
  // CHECK-NEXT: test.op7
         "test.op7"() : () -> ()
  // CHECK-NEXT: cf.br ^[[INNER_LOOP_ENTRY]]
         scf.continue [%inner] loc("continue2")
       } loc("loop3")
  // CHECK-NEXT: ^[[AFTER_INNER_LOOP:.*]]:
  // CHECK-NEXT: test.op8
       "test.op8"() : () -> ()
  // CHECK-NEXT: cf.br ^[[IF1_EXIT]]
     } loc("if1")
  // CHECK-NEXT: ^[[IF1_EXIT]]:
  // CHECK-NEXT: cf.br ^[[OUTER_LOOP_ENTRY]]
     scf.continue [%outer] loc("continue3")
   } loc("loop2")
  // CHECK-NEXT: ^[[FUNC_EXIT]]:
  // CHECK-NEXT: test.op9
   "test.op9"() : () -> ()
  // CHECK-NEXT: return
   return
}

// -----

// CHECK-LABEL: func @loop_with_iter_args
// CHECK-SAME: %[[INIT:.*]]: i32, %[[COND:.*]]: i1
func.func @loop_with_iter_args(%init: i32, %cond: i1) -> i32 {
  // CHECK: cf.br ^[[LOOP:.*]](%[[INIT]] : i32)
  %result = scf.loop token(%loop) iter_args(%arg = %init) : i32 -> i32 {
    // CHECK: ^[[LOOP]](%[[ARG:.*]]: i32):
    // CHECK: cf.cond_br %[[COND]], ^[[THEN:.*]], ^[[ELSE:.*]]
    scf.if %cond {
      // CHECK: ^[[THEN]]:
      // CHECK-NEXT: cf.br ^[[EXIT:.*]](%[[ARG]] : i32)
      scf.break [%loop] %arg : i32
    }
    // CHECK: ^[[ELSE]]:
    // CHECK-NEXT: cf.br ^[[LOOP]](%[[ARG]] : i32)
    scf.continue [%loop] %arg : i32
  }
  // CHECK: ^[[EXIT]](%[[RES:.*]]: i32):
  // CHECK-NEXT: return %[[RES]]
  return %result : i32
}

// -----

// CHECK-LABEL: func.func @if_results_with_break(
// CHECK-SAME: %[[COND:.*]]: i1, %[[X:.*]]: i32, %[[Y:.*]]: i32
func.func @if_results_with_break(%cond: i1, %x: i32, %y: i32) -> i32 {
  %r = scf.loop token(%token) -> i32 {
    // CHECK: cf.cond_br %[[COND]], ^[[THEN:.*]], ^[[ELSE:.*]]
    // CHECK: ^[[THEN]]:
    // CHECK-NEXT: cf.br ^[[EXIT:.*]](%[[X]] : i32)
    // CHECK: ^[[ELSE]]:
    // CHECK-NEXT: cf.br ^[[JOIN:.*]](%[[Y]] : i32)
    // CHECK: ^[[JOIN]](%[[VALUE:.*]]: i32):
    %v = scf.if %cond -> i32 {
      scf.break [%token] %x : i32
    } else {
      scf.yield %y : i32
    }
    // CHECK: cf.br ^[[EXIT]](%[[VALUE]] : i32)
    scf.break [%token] %v : i32
  }
  // CHECK: ^[[EXIT]](%[[RESULT:.*]]: i32):
  // CHECK-NEXT: return %[[RESULT]] : i32
  return %r : i32
}

// -----

// Multiple result types, an inner loop in the else branch, and payload-bearing
// exits to the outer loop must preserve all branch operands.
// CHECK-LABEL: func.func @multi_results_else_loop(
// CHECK-SAME: %[[COND:.*]]: i1, %[[X:.*]]: i32, %[[Y:.*]]: f32
func.func @multi_results_else_loop(%cond: i1, %x: i32, %y: f32) -> (i32, f32) {
  // CHECK: cf.br ^[[BODY:.*]](%[[X]], %[[Y]] : i32, f32)
  // CHECK: ^[[BODY]](%[[A:.*]]: i32, %[[B:.*]]: f32):
  %r:2 = scf.loop token(%outer) iter_args(%a = %x, %b = %y) : i32, f32 -> i32, f32 {
    // CHECK: cf.cond_br %[[COND]], ^[[THEN:.*]], ^[[ELSE:.*]]
    scf.if %cond {
      // CHECK: ^[[THEN]]:
      // CHECK-NEXT: cf.br ^[[BODY]](%[[A]], %[[B]] : i32, f32)
      scf.continue [%outer] %a, %b : i32, f32
    } else {
      // CHECK: ^[[ELSE]]:
      // CHECK: cf.cond_br %[[COND]], ^[[BREAK_OUTER:.*]], ^{{.*}}
      scf.loop token(%inner) {
        scf.if %cond {
          // CHECK: ^[[BREAK_OUTER]]:
          // CHECK-NEXT: cf.br ^[[EXIT:.*]](%[[A]], %[[B]] : i32, f32)
          scf.break [%outer] %a, %b : i32, f32
        }
        scf.break [%inner]
      }
    }
    // CHECK: cf.br ^[[EXIT]](%[[A]], %[[B]] : i32, f32)
    scf.break [%outer] %a, %b : i32, f32
  }
  // CHECK: ^[[EXIT]](%[[R0:.*]]: i32, %[[R1:.*]]: f32):
  // CHECK-NEXT: return %[[R0]], %[[R1]] : i32, f32
  return %r#0, %r#1 : i32, f32
}

// -----

// Nested SCF lowerings must leave CFG terminators last even when erasure is
// deferred by dialect conversion.
// CHECK-LABEL: func.func @structured_ops_in_loop(
// CHECK-SAME: %[[LB:.*]]: index, %[[UB:.*]]: index, %[[STEP:.*]]: index, %[[COND:.*]]: i1
func.func @structured_ops_in_loop(%lb: index, %ub: index, %step: index, %cond: i1) {
  scf.loop token(%loop) {
    // CHECK: cf.switch %{{.*}} : i64, [
    // CHECK-NEXT: default: ^[[DEFAULT:bb[0-9]+]],
    // CHECK-NEXT: 0: ^[[CASE:bb[0-9]+]]
    // CHECK: ^[[CASE]]:
    // CHECK-NEXT: cf.br ^[[SWITCH_CONT:bb[0-9]+]]
    // CHECK: ^[[DEFAULT]]:
    // CHECK-NEXT: cf.br ^[[SWITCH_CONT]]
    // CHECK: ^[[SWITCH_CONT]]:
    // CHECK-NEXT: cf.br ^[[FOR_HEADER:bb[0-9]+]]
    // CHECK: ^[[FOR_HEADER]](%[[IV:.*]]: index):
    scf.index_switch %lb
    case 0 { scf.yield }
    default { scf.yield }
    // CHECK: cf.cond_br %{{.*}}, ^[[FOR_BODY:bb[0-9]+]], ^[[FOR_EXIT:bb[0-9]+]]
    // CHECK: ^[[FOR_BODY]]:
    scf.for %i = %lb to %ub step %step {
      "test.for_body"() : () -> ()
    }
    // CHECK: test.for_body
    // CHECK-NEXT: arith.addi
    // CHECK-NEXT: cf.br ^[[FOR_HEADER]]
    // CHECK: ^[[FOR_EXIT]]:
    // CHECK-NEXT: cf.br ^[[WHILE_HEADER:bb[0-9]+]]
    // CHECK: ^[[WHILE_HEADER]]:
    // CHECK-NEXT: cf.cond_br %[[COND]], ^[[WHILE_BODY:bb[0-9]+]], ^[[WHILE_EXIT:bb[0-9]+]]
    // CHECK: ^[[WHILE_BODY]]:
    scf.while : () -> () {
      scf.condition(%cond)
    } do {
      "test.while_body"() : () -> ()
      scf.yield
    }
    // CHECK: test.while_body
    // CHECK-NEXT: cf.br ^[[WHILE_HEADER]]
    // CHECK: ^[[WHILE_EXIT]]:
    // CHECK-NEXT: cf.br ^[[EXECUTE:bb[0-9]+]]
    // CHECK: ^[[EXECUTE]]:
    // CHECK-NEXT: test.execute_body
    // CHECK-NEXT: cf.br ^[[EXECUTE_CONT:bb[0-9]+]]
    // CHECK: ^[[EXECUTE_CONT]]:
    scf.execute_region {
      "test.execute_body"() : () -> ()
      scf.yield
    }
    // CHECK: cf.br ^[[EXIT:bb[0-9]+]]
    scf.break [%loop]
  }
  // CHECK-NEXT: ^[[EXIT]]:
  // CHECK-NEXT: return
  return
}

// -----

// CHECK-LABEL: func.func @loop_in_for(
// CHECK: cf.cond_br %{{.*}}, ^[[FOR_BODY:bb[0-9]+]], ^[[EXIT:bb[0-9]+]]
// CHECK: ^[[FOR_BODY]]:
// CHECK-NEXT: cf.br ^[[LOOP:bb[0-9]+]]
// CHECK-NEXT: ^[[LOOP]]:
// CHECK-NEXT: "test.loop_body"()
// CHECK-NEXT: cf.br ^[[LATCH:bb[0-9]+]]
// CHECK-NEXT: ^[[LATCH]]:
// CHECK-NEXT: arith.addi
// CHECK-NEXT: cf.br
// CHECK-NEXT: ^[[EXIT]]:
// CHECK-NEXT: return
func.func @loop_in_for(%lb: index, %ub: index, %step: index) {
  scf.for %i = %lb to %ub step %step {
    scf.loop token(%loop) {
      "test.loop_body"() : () -> ()
      scf.break [%loop]
    }
  }
  return
}

// -----

// Both branches exit the loop. The if's result continuation is unreachable,
// but its block argument must remain well-typed until CFG cleanup.
// CHECK-LABEL: func.func @both_branches_break_with_results(
// CHECK-SAME: %[[COND:.*]]: i1, %[[X:.*]]: i32, %[[Y:.*]]: i32
// CHECK: cf.cond_br %[[COND]], ^[[THEN:bb[0-9]+]], ^[[ELSE:bb[0-9]+]]
// CHECK: ^[[THEN]]:
// CHECK-NEXT: cf.br ^[[EXIT:bb[0-9]+]](%[[X]] : i32)
// CHECK-NEXT: ^[[ELSE]]:
// CHECK-NEXT: cf.br ^[[EXIT]](%[[Y]] : i32)
// CHECK-NEXT: ^bb{{[0-9]+}}(%[[UNREACHABLE:.*]]: i32): // no predecessors
// CHECK-NEXT: cf.br ^[[UNREACHABLE_CONT:bb[0-9]+]]
// CHECK-NEXT: ^[[UNREACHABLE_CONT]]:
// CHECK-NEXT: cf.br ^[[EXIT]](%[[UNREACHABLE]] : i32)
// CHECK-NEXT: ^[[EXIT]](%[[RESULT:.*]]: i32):
// CHECK-NEXT: return %[[RESULT]] : i32
func.func @both_branches_break_with_results(%cond: i1, %x: i32, %y: i32) -> i32 {
  %r = scf.loop token(%token) -> i32 {
    %v = scf.if %cond -> i32 {
      scf.break [%token] %x : i32
    } else {
      scf.break [%token] %y : i32
    }
    scf.break [%token] %v : i32
  }
  return %r : i32
}

// -----

// With no break, the continuation is unreachable and the loop branches to itself.
// CHECK-LABEL: func.func @infinite_loop(
// CHECK: cf.br ^[[BODY:bb[0-9]+]]
// CHECK: ^[[BODY]]:
// CHECK-NEXT: cf.br ^[[BODY]]
// CHECK: return
func.func @infinite_loop() {
  scf.loop token(%loop) {
    scf.continue [%loop]
  }
  return
}

// -----

// A loop with exits nested in a switch case inside another loop: the switch
// must keep its terminator last while the inner loop is lowered.
// CHECK-LABEL: func.func @switch_with_inner_loop(
// CHECK: cf.switch %{{.*}} : i64, [
// CHECK-NEXT: default: ^[[DEFAULT:bb[0-9]+]],
// CHECK-NEXT: 0: ^[[CASE:bb[0-9]+]]
// CHECK: ^[[CASE]]:
// CHECK-NEXT: cf.br ^[[INNER:bb[0-9]+]]
// CHECK-NEXT: ^[[INNER]]:
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[BREAK:bb[0-9]+]], ^[[CONTINUE:bb[0-9]+]]
// CHECK-NEXT: ^[[BREAK]]:
// CHECK-NEXT: cf.br ^[[INNER_EXIT:bb[0-9]+]]
// CHECK-NEXT: ^[[CONTINUE]]:
// CHECK-NEXT: cf.br ^[[INNER]]
// CHECK-NEXT: ^[[INNER_EXIT]]:
// CHECK-NEXT: cf.br ^[[MERGE:bb[0-9]+]]
// CHECK-NEXT: ^[[DEFAULT]]:
// CHECK-NEXT: cf.br ^[[MERGE]]
// CHECK-NEXT: ^[[MERGE]]:
// CHECK-NEXT: cf.br ^[[EXIT:bb[0-9]+]]
// CHECK-NEXT: ^[[EXIT]]:
// CHECK-NEXT: return
func.func @switch_with_inner_loop(%i: index, %c: i1) {
  scf.loop token(%o) {
    scf.index_switch %i
    case 0 {
      scf.loop token(%in) {
        scf.if %c {
          scf.break [%in]
        }
        scf.continue [%in]
      }
      scf.yield
    }
    default {
      scf.yield
    }
    scf.break [%o]
  }
  return
}

// -----

// An inner loop converted inside an `scf.if` that also breaks the outer loop.
// CHECK-LABEL: func.func @loop_in_lowered_if(
// CHECK: cf.br ^[[OUTER:bb[0-9]+]]
// CHECK-NEXT: ^[[OUTER]]:
// CHECK-NEXT: cf.cond_br %{{.*}}, ^[[THEN:bb[0-9]+]], ^[[CONTINUE:bb[0-9]+]]
// CHECK-NEXT: ^[[THEN]]:
// CHECK-NEXT: cf.br ^[[INNER:bb[0-9]+]]
// CHECK-NEXT: ^[[INNER]]:
// CHECK-NEXT: cf.br ^[[INNER_EXIT:bb[0-9]+]]
// CHECK-NEXT: ^[[INNER_EXIT]]:
// CHECK-NEXT: cf.br ^[[EXIT:bb[0-9]+]]
// CHECK-NEXT: ^[[CONTINUE]]:
// CHECK-NEXT: cf.br ^[[OUTER]]
// CHECK-NEXT: ^[[EXIT]]:
// CHECK-NEXT: return
func.func @loop_in_lowered_if(%c: i1) {
  scf.loop token(%o) {
    scf.if %c {
      scf.loop token(%in) {
        scf.break [%in]
      }
      scf.break [%o]
    }
    scf.continue [%o]
  }
  return
}
