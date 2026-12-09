// RUN: mlir-opt %s -mlir-very-unsafe-disable-verifier-on-parsing -verify-each=false -convert-scf-to-cf -split-input-file -verify-diagnostics | FileCheck %s

// Deliberately bypass input verification to exercise the lowering's defensive
// token-user guard. Normal verified IR rejects this use in LoopOp::verifyRegions.
func.func @unsupported_token_user() {
  // expected-error @+1 {{failed to legalize operation 'scf.loop'}}
  scf.loop token(%token) {
    "test.use"(%token) : (token) -> ()
    scf.break [%token]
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
