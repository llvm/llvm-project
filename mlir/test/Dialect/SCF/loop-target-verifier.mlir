// RUN: mlir-opt %s -test-scf-loop-target-verifier -verify-diagnostics

// The test pass makes the second break use the first loop's token, which is
// outside textual SSA scope. It must fail the target ancestry verifier.
func.func @break_to_sibling_loop() {
  scf.loop token(%sibling) {
    scf.break [%sibling]
  }
  scf.loop token(%token) {
    // expected-error @+1 {{target token must be defined by an enclosing scf.loop}}
    scf.break [%token]
  }
  return
}
