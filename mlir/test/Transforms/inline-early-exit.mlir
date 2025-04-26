// RUN: mlir-opt %s -test-inline -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @escaping_region
// CHECK: test.propagates_region_exits
// CHECK: scf.break
func.func @escaping_region() {
  scf.loop token(%token) {
    // expected-remark @+1 {{region inlining rejected}}
    test.propagates_region_exits attributes {test.inline_region} {
      scf.break [%token]
    }
    scf.continue [%token]
  }
  return
}

// CHECK-LABEL: func.func @receiver_body
// CHECK: scf.loop
// CHECK: scf.break
func.func @receiver_body() {
  // expected-remark @+1 {{region inlining rejected}}
  scf.loop token(%token) {
    scf.break [%token]
  } {test.inline_region}
  return
}

// Only the selected source region matters: the sibling's exit remains in
// scope and must not prevent inlining the non-escaping then region.
// CHECK-LABEL: func.func @non_escaping_region_with_escaping_sibling
// CHECK: scf.if
// CHECK: } {test.inline_region}
// CHECK-NEXT: "test.inlinee"()
func.func @non_escaping_region_with_escaping_sibling(%cond: i1) {
  scf.loop token(%token) {
    // expected-remark @+1 {{region inlining accepted}}
    scf.if %cond {
      "test.inlinee"() : () -> ()
    } else {
      scf.break [%token]
    } {test.inline_region}
    scf.continue [%token]
  }
  return
}

// The selected then region contains a complete receiver, so its exits stay in
// scope after inlining. The else region's exit does not affect this query.
// CHECK-LABEL: func.func @nested_receiver_in_scope
func.func @nested_receiver_in_scope(%cond: i1) {
  scf.loop token(%outer) {
    // expected-remark @+1 {{region inlining accepted}}
    scf.if %cond {
      scf.loop token(%inner) {
        scf.break [%inner]
      }
    } else {
      scf.break [%outer]
    } {test.inline_region}
    scf.continue [%outer]
  }
  return
}

// A nested receiver that exits to an outer receiver does not keep the exit in
// scope when the selected then region is inlined.
// CHECK-LABEL: func.func @nested_receiver_escapes
// CHECK: scf.if
// CHECK: scf.loop
// CHECK: scf.break
func.func @nested_receiver_escapes(%cond: i1) {
  scf.loop token(%outer) {
    // expected-remark @+1 {{region inlining rejected}}
    scf.if %cond {
      scf.loop token(%inner) {
        scf.break [%outer]
      }
    } {test.inline_region}
    scf.continue [%outer]
  }
  return
}
