// RUN: mlir-opt %s --split-input-file --verify-diagnostics -allow-unregistered-dialect

func.func @loop_result_mismatch(%value : f32) {
 // expected-error @+1 {{'scf.loop' op along control flow edge from Operation scf.break to Operation scf.loop: successor operand type #0 'f32' should match successor input type #0 'i32'}}
 %result = scf.loop token(%loop) -> i32 {
   scf.break [%loop] %value : f32 // expected-note {{region branch point}}
 }
 return
}

// -----

// A PropagatesRegionExits op that is immediately nested in a
// RegionBranchOpInterface can contain a region terminator that targets an
// ancestor of that RegionBranchOpInterface. The intermediate RegionBranchOp
// must expose this as a possible propagated edge so the addressed receiver can
// verify the break operands against its results.
func.func @outer_loop_result_mismatch_through_if_in_inner_loop(%cond : i1,
                                                              %value : f32) {
 // expected-error @+1 {{'scf.loop' op along control flow edge from Operation scf.break to Operation scf.loop: successor operand type #0 'f32' should match successor input type #0 'i32'}}
 %result = scf.loop token(%outer) -> i32 {
   scf.loop token(%inner) {
     scf.if %cond {
       scf.break [%outer] %value : f32 // expected-note {{region branch point}}
     }
     scf.continue [%inner]
   }
   scf.continue [%outer]
 }
 return
}

// -----

func.func @loop_result_number_mismatch(%value : f32) {
 // expected-error @+1 {{'scf.loop' op along control flow edge from Operation scf.break to Operation scf.loop: region branch point has 1 operands, but region successor needs 2 inputs}}
 %result:2 = scf.loop token(%loop) -> f32, f32 {
   scf.break [%loop] %value : f32 // expected-note {{region branch point}}
 }
 return
}

// -----

func.func @loop_continue_mismatch(%init : i32, %value : f32) {
 // expected-error @+1 {{'scf.loop' op along control flow edge from Operation scf.continue to Region #0: successor operand type #0 'f32' should match successor input type #0 'i32'}}
 scf.loop token(%loop) iter_args(%next = %init) : i32 {
   scf.continue [%loop] %value : f32 // expected-note {{region branch point}}
 }
 return
}


// -----

func.func @loop_iterargs_type_mismatch(%init : i32, %value : f32) {
 // expected-error @+2 {{'scf.loop' op along control flow edge from parent to Region #0: successor operand type #0 'i32' should match successor input type #0 'f32'}}
 // expected-note @+1 {{region branch point}}
 "scf.loop"(%init) ({
    ^body(%token : token, %next : f32):
   scf.continue [%token] %init : i32
 })  : (i32) -> ()
 return
}

// -----

func.func @loop_iterargs_count_mismatch(%init : i32, %value : f32) {
 // expected-error @+2 {{'scf.loop' op along control flow edge from parent to Region #0: region branch point has 1 operands, but region successor needs 2 inputs}}
 // expected-note @+1 {{region branch point}}
 "scf.loop"(%init) ({
    ^body(%token : token, %next : i32, %next2 : f32):
   scf.continue [%token] %init : i32
 })  : (i32) -> ()
 return
}

// -----

// scf.for lacks PropagatesRegionExits, so it cannot be an intermediate
// parent for a break targeting an enclosing loop token.
func.func @break_through_for_missing_trait(%lb: index, %ub: index, %step: index, %cond: i1) {
  scf.loop token(%loop) {
    scf.for %i = %lb to %ub step %step {
      scf.if %cond {
        // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait}}
        scf.break [%loop]
      }
    }
    scf.continue [%loop]
  }
  return
}

// -----

// scf.while lacks PropagatesRegionExits, so break through it is rejected.
// The scf.while verifier catches this first as the after region must terminate
// with scf.yield.
func.func @while_rejects_break_terminator(%cond: i1) {
  %init = arith.constant true
  scf.loop token(%loop) {
    // expected-error @+1 {{'scf.while' op expects the 'after' region to terminate with 'scf.yield'}}
    scf.while(%arg = %init) : (i1) -> i1 {
      scf.condition(%arg) %arg : i1
    } do {
    ^bb0(%arg2: i1):
      // expected-note @+1 {{terminator here}}
      scf.break [%loop]
    }
    scf.continue [%loop]
  }
  return
}

// -----

// Verify that a break without a token target is rejected.
func.func @break_without_token() {
  scf.loop token(%loop) {
    // expected-error @+1 {{'scf.break' op expected 1 or more operands}}
    "scf.break"() : () -> ()
  }
  return
}

// -----

// Verify that a loop whose first region argument is not a control token is
// rejected. The break targets the outer loop so the inner loop does not need a
// self-targeting terminator, isolating the control-token check.
func.func @loop_non_token_control(%cond: i1) {
  "scf.loop"() ({
  ^bb0(%outer: token):
    // expected-error @+1 {{'scf.loop' op first region argument must be a control token}}
    "scf.loop"() ({
    ^bb1(%bad: i32):
      "scf.break"(%outer) : (token) -> ()
    }) : () -> ()
    "scf.continue"(%outer) : (token) -> ()
  }) : () -> ()
  return
}

// -----

func.func @non_terminator_token_use() {
  // expected-error @+1 {{control token may only be used as the target of scf.break or scf.continue}}
  scf.loop token(%token) {
    "test.use"(%token) : (token) -> ()
    scf.break [%token]
  }
  return
}

// -----

func.func @no_control_token_argument() {
  scf.loop token(%outer) {
    // expected-error @+1 {{expected a leading control token argument}}
    "scf.loop"() ({
      scf.break [%outer]
    }) : () -> ()
    scf.break [%outer]
  }
  return
}

// -----

func.func @token_unreg() {
  %t = "test.make_token"() : () -> token
  scf.loop token(%loop) {
    // expected-error @+1 {{target token must be an entry block argument of an scf.loop}}
    scf.break [%t]
  }
  return
}

// -----

func.func @token_testregion3(%c : i1) {
  scf.loop token(%loop) {
    "test.token.region"() ({
    ^bb0(%t: token):
      scf.if %c {
        // expected-error @+1 {{target token must be the control token of an scf.loop}}
        scf.break [%t]
      }
      "test.return"() : () -> ()
    }) : () -> ()
    scf.continue [%loop]
  }
  return
}

// -----

func.func @iterargs_parse(%x : i32, %y : i32) {
  // expected-error @+1 {{found different number of iter_args and types}}
  scf.loop token(%loop) iter_args(%a = %x, %b = %y) : i32 {
    scf.continue [%loop] %a, %b : i32, i32
  }
  return
}

// -----

func.func @continue_missing_iterargs(%init : i32) {
  // expected-error @+1 {{region branch point has 0 operands, but region successor needs 1 inputs}}
  scf.loop token(%loop) iter_args(%a = %init) : i32 {
    scf.continue [%loop] // expected-note {{region branch point}}
  }
  return
}

// -----

func.func @count_mismatch_continue(%x : i32) {
  scf.loop token(%loop) { // expected-error {{region branch point has 1 operands, but region successor needs 0 inputs}}
    scf.continue [%loop] %x : i32 // expected-note {{region branch point}}
  }
  return
}

// -----

func.func @break_through_index_switch(%index: index, %cond: i1) {
  scf.loop token(%token) {
    scf.index_switch %index
    default {
      scf.if %cond {
        // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait}}
        scf.break [%token]
      }
      scf.yield
    }
    scf.continue [%token]
  }
  return
}

// -----

func.func @break_through_execute_region() {
  scf.loop token(%token) {
    scf.execute_region {
      // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait}}
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// -----

func.func @break_through_forall() {
  scf.loop token(%token) {
    %true = arith.constant true
    scf.forall (%i) in (4) {
      scf.if %true {
        // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait}}
        scf.break [%token]
      }
    }
    scf.continue [%token]
  }
  return
}

// -----

func.func @unregistered_propagator() {
  scf.loop token(%token) {
    "unregistered.op"() ({
      // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait}}
      scf.break [%token]
    }) : () -> ()
    scf.continue [%token]
  }
  return
}

// -----

func.func @multiple_blocks() {
  // expected-error @+1 {{expects region #0 to have 0 or 1 blocks}}
  "scf.loop"() ({
  ^bb0(%token: token):
    cf.br ^bb1
  ^bb1:
    scf.break [%token]
  }) : () -> ()
  return
}

// -----

func.func @token_payload() {
  scf.loop token(%token) {
    // expected-error @+1 {{must be variadic of any non-token type}}
    scf.break [%token] %token : token
  }
  return
}

// -----

func.func @missing_else(%c: i1) {
  scf.loop token(%token) {
    // expected-error @+1 {{must have an else block if defining values}}
    %r = scf.if %c -> i32 {
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// -----

// A loop has no implicit terminator, and rejects ordinary region returns.
func.func @loop_rejects_non_exit_terminator() {
  // expected-error @+1 {{expects its body to end with scf.break or scf.continue}}
  scf.loop token(%token) {
    "test.valid"() : () -> ()
  }
  return
}

// -----

func.func @if_rejects_non_exit_terminator(%cond: i1) {
  scf.loop token(%token) {
    // expected-error @+2 {{expects regions to end with 'scf.yield'}}
    // expected-note @+1 {{in custom textual format, the absence of terminator implies 'scf.yield'}}
    scf.if %cond {
      "test.valid"() : () -> ()
    }
    scf.break [%token]
  }
  return
}

// -----

// Ops that are registered but do not propagate region exits are boundaries
// that a token may not cross.
func.func @token_crosses_scf_parallel(%c: i1, %lb: index, %ub: index, %st: index) {
  scf.loop token(%t) {
    scf.parallel (%i) = (%lb) to (%ub) step (%st) {
      // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait: "scf.parallel"}}
      scf.if %c { scf.break [%t] }
    }
    scf.continue [%t]
  }
  return
}

// -----

func.func @token_crosses_affine_for(%c: i1) {
  scf.loop token(%t) {
    affine.for %i = 0 to 4 {
      // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait: "affine.for"}}
      scf.if %c { scf.break [%t] }
    }
    scf.continue [%t]
  }
  return
}

// -----

func.func @token_crosses_while_before_region(%c: i1) {
  scf.loop token(%t) {
    scf.while : () -> () {
      // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait: "scf.while"}}
      scf.if %c { scf.break [%t] }
      scf.condition(%c)
    } do {
      scf.yield
    }
    scf.continue [%t]
  }
  return
}

// -----

func.func @token_crosses_affine_if(%n: index) {
  scf.loop token(%t) {
    affine.if affine_set<(d0) : (d0 >= 0)>(%n) {
      // expected-error @+1 {{target token crosses an op that does not have the PropagatesRegionExits trait: "affine.if"}}
      scf.break [%t]
    }
    scf.continue [%t]
  }
  return
}
