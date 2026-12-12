// RUN: mlir-opt %s -test-last-modified -split-input-file 2>&1 | FileCheck %s --check-prefix=CHECK
// RUN: mlir-opt %s -test-last-modified -split-input-file 2>&1 | FileCheck %s --check-prefix=TRANSFER

// CHECK-LABEL: test_tag: direct_break
// CHECK: operand #0
// CHECK-NEXT: - before
func.func @direct_break(%m: memref<i32>, %v: i32) -> memref<i32> {
  memref.store %v, %m[] {tag_name = "before"} : memref<i32>
  scf.loop token(%loop) {
    scf.break [%loop]
  }
  return {tag = "direct_break"} %m : memref<i32>
}

// -----

// CHECK-LABEL: test_tag: nested_break
// CHECK: operand #0
// CHECK-DAG: - then
// CHECK-DAG: - else
func.func @nested_break(%m: memref<i32>, %v: i32, %cond: i1) -> memref<i32> {
  scf.loop token(%loop) {
    scf.if %cond {
      memref.store %v, %m[] {tag_name = "then"} : memref<i32>
      scf.break [%loop]
    } else {
      memref.store %v, %m[] {tag_name = "else"} : memref<i32>
      scf.break [%loop]
    }
    scf.continue [%loop]
  }
  return {tag = "nested_break"} %m : memref<i32>
}

// -----

// A predecessor in an if's else region still comes from region 0 of the loop.
// Both the continue edge and the nested break edge must invoke the loop's
// transfer hook, with indices belonging to that receiver.
// TRANSFER-DAG: Region transfer: scf.loop from 0 to 0
// TRANSFER-DAG: Region transfer: scf.loop from 0 to parent
func.func @nested_region_transfers(%cond: i1, %m: memref<i32>, %v: i32) -> memref<i32> {
  scf.loop token(%loop) {
    memref.store %v, %m[] : memref<i32>
    scf.if %cond {
      scf.break [%loop]
    } else {
      scf.continue [%loop]
    }
    scf.continue [%loop]
  } {test.print_region_transfers}
  return {tag = "transfers"} %m : memref<i32>
}

// -----

// An immediate terminator of the inner loop bypasses the inner continuation
// and an intervening receiver. Only the store inside the innermost loop reaches
// the outer result.
// CHECK-LABEL: test_tag: cross_two_receivers
// CHECK: operand #0
// CHECK-NEXT: - innermost
func.func @cross_two_receivers(%m: memref<i32>, %v: i32) -> memref<i32> {
  scf.loop token(%outer) {
    scf.loop token(%middle) {
      scf.loop token(%inner) {
        memref.store %v, %m[] {tag_name = "innermost"} : memref<i32>
        scf.break [%outer]
      }
      memref.store %v, %m[] {tag_name = "unreachable_inner"} : memref<i32>
      scf.break [%middle]
    }
    memref.store %v, %m[] {tag_name = "unreachable_middle"} : memref<i32>
    scf.continue [%outer]
  }
  return {tag = "cross_two_receivers"} %m : memref<i32>
}
