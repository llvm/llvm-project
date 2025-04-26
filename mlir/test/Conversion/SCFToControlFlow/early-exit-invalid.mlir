// RUN: mlir-opt %s -convert-scf-to-cf -split-input-file -verify-diagnostics | FileCheck %s

// A propagator without a lowering keeps the predecessor nested.
func.func @nested_predecessor() {
  // expected-error @+1 {{failed to legalize operation 'scf.loop'}}
  scf.loop token(%token) {
    test.propagates_region_exits {
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// -----

// CHECK-LABEL: func.func @supported_sibling(
// CHECK: cf.br ^[[BODY:bb[0-9]+]]
// CHECK-NEXT: ^[[BODY]]:
// CHECK-NEXT: cf.br ^[[EXIT:bb[0-9]+]]
// CHECK-NEXT: ^[[EXIT]]:
// CHECK-NEXT: return
func.func @supported_sibling() {
  scf.loop token(%token) {
    scf.break [%token]
  }
  return
}

// -----

// The inner loop converts but the outer one cannot (its predecessor sits under
// an op without a lowering). This checks the outer-loop legalization diagnostic
// after attempting to lower a nested loop.
func.func @outer_fails_after_inner_converted(%c: i1, %x: i32) -> i32 {
  // expected-error @+1 {{failed to legalize operation 'scf.loop'}}
  %r = scf.loop token(%o) iter_args(%a = %x) : i32 -> i32 {
    %v = scf.loop token(%i) iter_args(%b = %a) : i32 -> i32 {
      scf.if %c { scf.break [%i] %b : i32 }
      scf.continue [%i] %b : i32
    }
    test.propagates_region_exits {
      scf.break [%o] %v : i32
    }
    scf.continue [%o] %v : i32
  }
  return %r : i32
}
