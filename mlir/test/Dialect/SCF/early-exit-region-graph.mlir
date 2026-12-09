// RUN: mlir-opt %s -print-region-branch-op-interface | FileCheck %s

// The continue leaves the if's region graph. It does not create a cycle
// between that if's own regions, even though both bodies have region number 0.
// CHECK: Found RegionBranchOpInterface operation: scf.loop
// CHECK-NEXT: - Has loop: 1
// CHECK-NEXT: - Region #0 is repetitive: 1
// CHECK: Found RegionBranchOpInterface operation: scf.if
// CHECK-NEXT: - Has loop: 0
// CHECK-NEXT: - Region #0 is repetitive: 0
// CHECK-NEXT: - Region #1 is repetitive: 0
func.func @continue_through_if(%c: i1) {
  scf.loop token(%token) {
    scf.if %c {
      scf.continue [%token]
    }
    scf.break [%token]
  }
  return
}


// Exits in both regions must be attributed to the enclosing receiver, while
// neither creates an edge back into the if's own region graph.
// CHECK: Found RegionBranchOpInterface operation: scf.loop
// CHECK-NEXT: - Has loop: 1
// CHECK-NEXT: - Region #0 is repetitive: 1
// CHECK: Found RegionBranchOpInterface operation: scf.if
// CHECK-NEXT: - Has loop: 0
// CHECK-NEXT: - Region #0 is repetitive: 0
// CHECK-NEXT: - Region #1 is repetitive: 0
func.func @exits_in_both_regions(%c: i1) {
  scf.loop token(%token) {
    scf.if %c {
      scf.continue [%token]
    } else {
      scf.break [%token]
    }
    scf.break [%token]
  }
  return
}
