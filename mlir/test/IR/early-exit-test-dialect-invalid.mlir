// RUN: mlir-opt %s --split-input-file --verify-diagnostics

func.func @non_index_depth(%depth: i32) {
  test.breakable_loop {
    // expected-error @+1 {{operand #0 must be index}}
    "test.dynamic_break"(%depth) : (i32) -> ()
  }
  return
}

// -----

func.func @no_reachable_loop(%depth: index) {
  // expected-error @+1 {{must be nested inside a reachable test.breakable_loop}}
  test.dynamic_break %depth
}

// -----

func.func @zero_depth() {
  %c0 = arith.constant 0 : index
  test.breakable_loop {
    // expected-error @+1 {{depth must be positive}}
    test.dynamic_continue %c0
  }
  return
}

// -----

func.func @too_deep() {
  %c2 = arith.constant 2 : index
  test.breakable_loop {
    // expected-error @+1 {{constant depth exceeds the number of reachable test.breakable_loop operations}}
    test.dynamic_break %c2
  }
  return
}

// -----

func.func @blocked_parent() {
  %c1 = arith.constant 1 : index
  test.breakable_loop {
    "test.any_cond"() ({
      // expected-error @+1 {{depth target crosses an op that does not have the PropagatesRegionExits trait}}
      test.dynamic_break %c1
    }) : () -> ()
    test.dynamic_continue %c1
  }
  return
}

// -----

func.func @dynamic_depth_blocked_outer(%depth: index) {
  %c1 = arith.constant 1 : index
  test.breakable_loop {
    test.single_no_terminator_custom_asm_op {
      test.breakable_loop {
        // expected-error @+1 {{dynamic depth may target across an op that does not have the PropagatesRegionExits trait}}
        test.dynamic_break %depth
      }
    }
    test.dynamic_continue %c1
  }
  return
}

// -----

// Constant depths select one concrete loop, so payload mismatches are still
// diagnosed against that selected target.
func.func @constant_break_payload_mismatch(%value: f32) -> i32 {
  %c1 = arith.constant 1 : index
  %result = test.breakable_loop -> i32 {
    // expected-error @+1 {{payload operand #0 has type 'f32', but target results}}
    test.dynamic_break %c1 %value : f32
  }
  return %result : i32
}

// -----

// Dynamic depths filter out incompatible targets. This is still invalid when
// filtering leaves no target that can accept the terminator payload.
func.func @dynamic_break_no_compatible_target(%depth: index, %value: f32) -> i32 {
  %result = test.breakable_loop -> i32 {
    // expected-error @+1 {{dynamic depth has no compatible test.breakable_loop target}}
    test.dynamic_break %depth %value : f32
  }
  return %result : i32
}

// -----

func.func @unsupported_loop_terminator() {
  // expected-error @+1 {{expected test.dynamic_break or test.dynamic_continue}}
  test.breakable_loop {
    "test.return"() : () -> ()
  }
  return
}

// -----

func.func @payload_count_mismatch(%x: i32) -> (i32, i32) {
  %one = arith.constant 1 : index
  %r:2 = test.breakable_loop -> i32, i32 {
    // expected-error @+1 {{has 1 payload operands, but target results expects 2}}
    test.dynamic_break %one %x : i32
  }
  return %r#0, %r#1 : i32, i32
}

// -----

func.func @negative_depth() {
  %negative = arith.constant -1 : index
  test.breakable_loop {
    // expected-error @+1 {{depth must be positive}}
    test.dynamic_break %negative
  }
  return
}

// -----

func.func @constant_depth_crosses_blocker() {
  %two = arith.constant 2 : index
  test.breakable_loop {
    test.single_no_terminator_custom_asm_op {
      test.breakable_loop {
        // expected-error @+1 {{depth target crosses an op that does not have the PropagatesRegionExits trait}}
        test.dynamic_break %two
      }
    }
    %one = arith.constant 1 : index
    test.dynamic_continue %one
  }
  return
}

// -----

// expected-error @+1 {{operation with PropagatesRegionExits trait must have regions}}
"test.invalid_propagates_region_exits"() : () -> ()

// -----

func.func @unaccepted_nested_terminator(%cond: i1) {
  %one = arith.constant 1 : index
  // expected-error @+1 {{does not accept terminator: "test.unaccepted_break"}}
  test.breakable_loop {
    scf.if %cond {
      "test.unaccepted_break"() : () -> ()
    }
    test.dynamic_continue %one
  }
  return
}

// -----

// expected-error @+1 {{region #0 ('body') failed to verify constraint: region with 1 blocks}}
"test.breakable_loop"() ({}) : () -> ()

// -----

func.func @propagator_without_branch_interface() {
  scf.loop token(%loop) {
    // expected-error @+1 {{region-exit propagators must implement RegionBranchOpInterface}}
    "test.invalid_region_exit_propagator"() ({
      scf.break [%loop]
    }) : () -> ()
    scf.continue [%loop]
  }
  return
}

// -----

func.func @omitted_exit_edge() {
  scf.loop token(%token) {
    // expected-error @+1 {{potential region-exit target has no region successor}}
    test.propagates_region_exits attributes {test.omit_exit_edge} {
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// -----

func.func @wrong_exit_owner() {
  scf.loop token(%token) {
    // expected-error @+1 {{region successor owner is not a potential region-exit target}}
    test.propagates_region_exits attributes {test.wrong_exit_edge} {
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// -----

func.func @receiver_without_branch_interface() {
  "test.invalid_region_exit_receiver"() ({
    // expected-error @+1 {{region successor owner is not a potential region-exit target}}
    test.propagates_region_exits {
      "test.unaccepted_break"() : () -> ()
    }
    "test.return"() : () -> ()
  }) : () -> ()
  return
}
