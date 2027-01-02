// RUN: mlir-opt %s --verify-diagnostics --allow-unregistered-dialect

func.func @exists_patterns_region_no_unregistered_operations() {
  // expected-error @below {{'patterns' region #0 may only contain SMT dialect operations}}
  %1 = smt.exists ["a"] {
  ^bb0(%arg2: !smt.bool):
    smt.yield %arg2 : !smt.bool
  } patterns {
  ^bb0(%arg2: !smt.bool):
    // expected-note @below {{first non-SMT operation here}}
    "foo.bar"() : () -> ()
    smt.yield %arg2 : !smt.bool
  }
  return
}
