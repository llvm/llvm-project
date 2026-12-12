// RUN: mlir-opt %s -pass-pipeline="builtin.module(func.func(test-print-dominance))" -split-input-file | FileCheck %s

// CHECK-LABEL: Testing : func_condBranch
func.func @func_condBranch(%cond : i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  cf.br ^exit
^bb2:
  cf.br ^exit
^exit:
  return
}

// CHECK: --- DominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 0
// CHECK: Nearest(0, 2) = 0
// CHECK: Nearest(0, 3) = 0
// CHECK: Nearest(0, 4) = 4
// CHECK: Nearest(1, 0) = 0
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 0
// CHECK: Nearest(1, 3) = 0
// CHECK: Nearest(1, 4) = 4
// CHECK: Nearest(2, 0) = 0
// CHECK: Nearest(2, 1) = 0
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 0
// CHECK: Nearest(2, 4) = 4
// CHECK: Nearest(3, 0) = 0
// CHECK: Nearest(3, 1) = 0
// CHECK: Nearest(3, 2) = 0
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(4, 0) = 4
// CHECK: Nearest(4, 1) = 4
// CHECK: Nearest(4, 2) = 4
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4

// CHECK: --- PostDominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 3
// CHECK: Nearest(0, 2) = 3
// CHECK: Nearest(0, 3) = 3
// CHECK: Nearest(0, 4) = 4
// CHECK: Nearest(1, 0) = 3
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 3
// CHECK: Nearest(1, 3) = 3
// CHECK: Nearest(1, 4) = 4
// CHECK: Nearest(2, 0) = 3
// CHECK: Nearest(2, 1) = 3
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 3
// CHECK: Nearest(2, 4) = 4
// CHECK: Nearest(3, 0) = 3
// CHECK: Nearest(3, 1) = 3
// CHECK: Nearest(3, 2) = 3
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(4, 0) = 4
// CHECK: Nearest(4, 1) = 4
// CHECK: Nearest(4, 2) = 4
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4

// CHECK: --- Block Dominance relationship ---
// CHECK: dominates(0, 0) = 1 (properly = 0)
// CHECK: dominates(0, 1) = 1 (properly = 1)
// CHECK: dominates(0, 2) = 1 (properly = 1)
// CHECK: dominates(0, 3) = 1 (properly = 1)
// CHECK: dominates(0, 4) = 0 (properly = 0)
// CHECK: dominates(1, 0) = 0 (properly = 0)
// CHECK: dominates(1, 1) = 1 (properly = 0)
// CHECK: dominates(1, 2) = 0 (properly = 0)
// CHECK: dominates(1, 3) = 0 (properly = 0)
// CHECK: dominates(1, 4) = 0 (properly = 0)
// CHECK: dominates(2, 0) = 0 (properly = 0)
// CHECK: dominates(2, 1) = 0 (properly = 0)
// CHECK: dominates(2, 2) = 1 (properly = 0)
// CHECK: dominates(2, 3) = 0 (properly = 0)
// CHECK: dominates(2, 4) = 0 (properly = 0)
// CHECK: dominates(3, 0) = 0 (properly = 0)
// CHECK: dominates(3, 1) = 0 (properly = 0)
// CHECK: dominates(3, 2) = 0 (properly = 0)
// CHECK: dominates(3, 3) = 1 (properly = 0)
// CHECK: dominates(3, 4) = 0 (properly = 0)
// CHECK: dominates(4, 0) = 1 (properly = 1)
// CHECK: dominates(4, 1) = 1 (properly = 1)
// CHECK: dominates(4, 2) = 1 (properly = 1)
// CHECK: dominates(4, 3) = 1 (properly = 1)
// CHECK: dominates(4, 4) = 1 (properly = 1)

// CHECK: --- Block PostDominance relationship ---
// CHECK: postdominates(0, 0) = 1 (properly = 0)
// CHECK: postdominates(0, 1) = 0 (properly = 0)
// CHECK: postdominates(0, 2) = 0 (properly = 0)
// CHECK: postdominates(0, 3) = 0 (properly = 0)
// CHECK: postdominates(0, 4) = 0 (properly = 0)
// CHECK: postdominates(1, 0) = 0 (properly = 0)
// CHECK: postdominates(1, 1) = 1 (properly = 0)
// CHECK: postdominates(1, 2) = 0 (properly = 0)
// CHECK: postdominates(1, 3) = 0 (properly = 0)
// CHECK: postdominates(1, 4) = 0 (properly = 0)
// CHECK: postdominates(2, 0) = 0 (properly = 0)
// CHECK: postdominates(2, 1) = 0 (properly = 0)
// CHECK: postdominates(2, 2) = 1 (properly = 0)
// CHECK: postdominates(2, 3) = 0 (properly = 0)
// CHECK: postdominates(2, 4) = 0 (properly = 0)
// CHECK: postdominates(3, 0) = 1 (properly = 1)
// CHECK: postdominates(3, 1) = 1 (properly = 1)
// CHECK: postdominates(3, 2) = 1 (properly = 1)
// CHECK: postdominates(3, 3) = 1 (properly = 0)
// CHECK: postdominates(3, 4) = 0 (properly = 0)
// CHECK: postdominates(4, 0) = 1 (properly = 1)
// CHECK: postdominates(4, 1) = 1 (properly = 1)
// CHECK: postdominates(4, 2) = 1 (properly = 1)
// CHECK: postdominates(4, 3) = 1 (properly = 1)
// CHECK: postdominates(4, 4) = 1 (properly = 1)

// CHECK: module attributes {test.block_ids = array<i64: 4>}
// CHECK:   func.func @func_condBranch({{.*}}) attributes {test.block_ids = array<i64: 0, 1, 2, 3>}

// -----

// CHECK-LABEL: Testing : func_loop
func.func @func_loop(%arg0 : i32, %arg1 : i32) {
  cf.br ^loopHeader(%arg0 : i32)
^loopHeader(%counter : i32):
  %lessThan = arith.cmpi slt, %counter, %arg1 : i32
  cf.cond_br %lessThan, ^loopBody, ^exit
^loopBody:
  %const0 = arith.constant 1 : i32
  %inc = arith.addi %counter, %const0 : i32
  cf.br ^loopHeader(%inc : i32)
^exit:
  return
}

// CHECK: --- DominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 0
// CHECK: Nearest(0, 2) = 0
// CHECK: Nearest(0, 3) = 0
// CHECK: Nearest(0, 4) = 4
// CHECK: Nearest(1, 0) = 0
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 1
// CHECK: Nearest(1, 3) = 1
// CHECK: Nearest(1, 4) = 4
// CHECK: Nearest(2, 0) = 0
// CHECK: Nearest(2, 1) = 1
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 1
// CHECK: Nearest(2, 4) = 4
// CHECK: Nearest(3, 0) = 0
// CHECK: Nearest(3, 1) = 1
// CHECK: Nearest(3, 2) = 1
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(4, 0) = 4
// CHECK: Nearest(4, 1) = 4
// CHECK: Nearest(4, 2) = 4
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4

// CHECK: --- PostDominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 1
// CHECK: Nearest(0, 2) = 1
// CHECK: Nearest(0, 3) = 3
// CHECK: Nearest(0, 4) = 4
// CHECK: Nearest(1, 0) = 1
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 1
// CHECK: Nearest(1, 3) = 3
// CHECK: Nearest(1, 4) = 4
// CHECK: Nearest(2, 0) = 1
// CHECK: Nearest(2, 1) = 1
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 3
// CHECK: Nearest(2, 4) = 4
// CHECK: Nearest(3, 0) = 3
// CHECK: Nearest(3, 1) = 3
// CHECK: Nearest(3, 2) = 3
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(4, 0) = 4
// CHECK: Nearest(4, 1) = 4
// CHECK: Nearest(4, 2) = 4
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4

// CHECK: --- Block Dominance relationship ---
// CHECK: dominates(0, 0) = 1 (properly = 0)
// CHECK: dominates(0, 1) = 1 (properly = 1)
// CHECK: dominates(0, 2) = 1 (properly = 1)
// CHECK: dominates(0, 3) = 1 (properly = 1)
// CHECK: dominates(0, 4) = 0 (properly = 0)
// CHECK: dominates(1, 0) = 0 (properly = 0)
// CHECK: dominates(1, 1) = 1 (properly = 0)
// CHECK: dominates(1, 2) = 1 (properly = 1)
// CHECK: dominates(1, 3) = 1 (properly = 1)
// CHECK: dominates(1, 4) = 0 (properly = 0)
// CHECK: dominates(2, 0) = 0 (properly = 0)
// CHECK: dominates(2, 1) = 0 (properly = 0)
// CHECK: dominates(2, 2) = 1 (properly = 0)
// CHECK: dominates(2, 3) = 0 (properly = 0)
// CHECK: dominates(2, 4) = 0 (properly = 0)
// CHECK: dominates(3, 0) = 0 (properly = 0)
// CHECK: dominates(3, 1) = 0 (properly = 0)
// CHECK: dominates(3, 2) = 0 (properly = 0)
// CHECK: dominates(3, 3) = 1 (properly = 0)
// CHECK: dominates(3, 4) = 0 (properly = 0)
// CHECK: dominates(4, 0) = 1 (properly = 1)
// CHECK: dominates(4, 1) = 1 (properly = 1)
// CHECK: dominates(4, 2) = 1 (properly = 1)
// CHECK: dominates(4, 3) = 1 (properly = 1)
// CHECK: dominates(4, 4) = 1 (properly = 1)

// CHECK: --- Block PostDominance relationship ---
// CHECK: postdominates(0, 0) = 1 (properly = 0)
// CHECK: postdominates(0, 1) = 0 (properly = 0)
// CHECK: postdominates(0, 2) = 0 (properly = 0)
// CHECK: postdominates(0, 3) = 0 (properly = 0)
// CHECK: postdominates(0, 4) = 0 (properly = 0)
// CHECK: postdominates(1, 0) = 1 (properly = 1)
// CHECK: postdominates(1, 1) = 1 (properly = 0)
// CHECK: postdominates(1, 2) = 1 (properly = 1)
// CHECK: postdominates(1, 3) = 0 (properly = 0)
// CHECK: postdominates(1, 4) = 0 (properly = 0)
// CHECK: postdominates(2, 0) = 0 (properly = 0)
// CHECK: postdominates(2, 1) = 0 (properly = 0)
// CHECK: postdominates(2, 2) = 1 (properly = 0)
// CHECK: postdominates(2, 3) = 0 (properly = 0)
// CHECK: postdominates(2, 4) = 0 (properly = 0)
// CHECK: postdominates(3, 0) = 1 (properly = 1)
// CHECK: postdominates(3, 1) = 1 (properly = 1)
// CHECK: postdominates(3, 2) = 1 (properly = 1)
// CHECK: postdominates(3, 3) = 1 (properly = 0)
// CHECK: postdominates(3, 4) = 0 (properly = 0)
// CHECK: postdominates(4, 0) = 1 (properly = 1)
// CHECK: postdominates(4, 1) = 1 (properly = 1)
// CHECK: postdominates(4, 2) = 1 (properly = 1)
// CHECK: postdominates(4, 3) = 1 (properly = 1)
// CHECK: postdominates(4, 4) = 1 (properly = 1)

// CHECK: module attributes {test.block_ids = array<i64: 4>}
// CHECK:   func.func @func_loop({{.*}}) attributes {test.block_ids = array<i64: 0, 1, 2, 3>}

// -----

// CHECK-LABEL: Testing : nested_region
func.func @nested_region(%arg0 : index, %arg1 : index, %arg2 : index) {
  scf.for %arg3 = %arg0 to %arg1 step %arg2 { }
  return
}

// CHECK: --- DominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 1
// CHECK: Nearest(0, 2) = 2
// CHECK: Nearest(1, 0) = 1
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 2
// CHECK: Nearest(2, 0) = 2
// CHECK: Nearest(2, 1) = 2
// CHECK: Nearest(2, 2) = 2

// CHECK: --- PostDominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 1
// CHECK: Nearest(0, 2) = 2
// CHECK: Nearest(1, 0) = 1
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 2
// CHECK: Nearest(2, 0) = 2
// CHECK: Nearest(2, 1) = 2
// CHECK: Nearest(2, 2) = 2

// CHECK: --- Block Dominance relationship ---
// CHECK: dominates(0, 0) = 1 (properly = 0)
// CHECK: dominates(0, 1) = 0 (properly = 0)
// CHECK: dominates(0, 2) = 0 (properly = 0)
// CHECK: dominates(1, 0) = 1 (properly = 1)
// CHECK: dominates(1, 1) = 1 (properly = 0)
// CHECK: dominates(1, 2) = 0 (properly = 0)
// CHECK: dominates(2, 0) = 1 (properly = 1)
// CHECK: dominates(2, 1) = 1 (properly = 1)
// CHECK: dominates(2, 2) = 1 (properly = 1)

// CHECK: --- Block PostDominance relationship ---
// CHECK: postdominates(0, 0) = 1 (properly = 0)
// CHECK: postdominates(0, 1) = 0 (properly = 0)
// CHECK: postdominates(0, 2) = 0 (properly = 0)
// CHECK: postdominates(1, 0) = 1 (properly = 1)
// CHECK: postdominates(1, 1) = 1 (properly = 0)
// CHECK: postdominates(1, 2) = 0 (properly = 0)
// CHECK: postdominates(2, 0) = 1 (properly = 1)
// CHECK: postdominates(2, 1) = 1 (properly = 1)
// CHECK: postdominates(2, 2) = 1 (properly = 1)

// CHECK: module attributes {test.block_ids = array<i64: 2>} {
// CHECK:   func.func @nested_region({{.*}}) attributes {test.block_ids = array<i64: 1>} {
// CHECK:     scf.for {{.*}} {
// CHECK:     } {test.block_ids = array<i64: 0>}
// CHECK:     return
// CHECK:   }
// CHECK: }

// -----

// CHECK-LABEL: Testing : nested_region2
func.func @nested_region2(%arg0 : index, %arg1 : index, %arg2 : index) {
  scf.for %arg3 = %arg0 to %arg1 step %arg2 {
    scf.for %arg4 = %arg0 to %arg1 step %arg2 {
      scf.for %arg5 = %arg0 to %arg1 step %arg2 { }
    }
  }
  return
}

// CHECK: --- DominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 1
// CHECK: Nearest(0, 2) = 2
// CHECK: Nearest(0, 3) = 3
// CHECK: Nearest(0, 4) = 4
// CHECK: Nearest(1, 0) = 1
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 2
// CHECK: Nearest(1, 3) = 3
// CHECK: Nearest(1, 4) = 4
// CHECK: Nearest(2, 0) = 2
// CHECK: Nearest(2, 1) = 2
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 3
// CHECK: Nearest(2, 4) = 4
// CHECK: Nearest(3, 0) = 3
// CHECK: Nearest(3, 1) = 3
// CHECK: Nearest(3, 2) = 3
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(4, 0) = 4
// CHECK: Nearest(4, 1) = 4
// CHECK: Nearest(4, 2) = 4
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4

// CHECK: --- PostDominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 1
// CHECK: Nearest(0, 2) = 2
// CHECK: Nearest(0, 3) = 3
// CHECK: Nearest(0, 4) = 4
// CHECK: Nearest(1, 0) = 1
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 2
// CHECK: Nearest(1, 3) = 3
// CHECK: Nearest(1, 4) = 4
// CHECK: Nearest(2, 0) = 2
// CHECK: Nearest(2, 1) = 2
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 3
// CHECK: Nearest(2, 4) = 4
// CHECK: Nearest(3, 0) = 3
// CHECK: Nearest(3, 1) = 3
// CHECK: Nearest(3, 2) = 3
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(4, 0) = 4
// CHECK: Nearest(4, 1) = 4
// CHECK: Nearest(4, 2) = 4
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4

// CHECK: --- Block Dominance relationship ---
// CHECK: dominates(0, 0) = 1 (properly = 0)
// CHECK: dominates(0, 1) = 0 (properly = 0)
// CHECK: dominates(0, 2) = 0 (properly = 0)
// CHECK: dominates(0, 3) = 0 (properly = 0)
// CHECK: dominates(0, 4) = 0 (properly = 0)
// CHECK: dominates(1, 0) = 1 (properly = 1)
// CHECK: dominates(1, 1) = 1 (properly = 0)
// CHECK: dominates(1, 2) = 0 (properly = 0)
// CHECK: dominates(1, 3) = 0 (properly = 0)
// CHECK: dominates(1, 4) = 0 (properly = 0)
// CHECK: dominates(2, 0) = 1 (properly = 1)
// CHECK: dominates(2, 1) = 1 (properly = 1)
// CHECK: dominates(2, 2) = 1 (properly = 0)
// CHECK: dominates(2, 3) = 0 (properly = 0)
// CHECK: dominates(2, 4) = 0 (properly = 0)
// CHECK: dominates(3, 0) = 1 (properly = 1)
// CHECK: dominates(3, 1) = 1 (properly = 1)
// CHECK: dominates(3, 2) = 1 (properly = 1)
// CHECK: dominates(3, 3) = 1 (properly = 0)
// CHECK: dominates(3, 4) = 0 (properly = 0)
// CHECK: dominates(4, 0) = 1 (properly = 1)
// CHECK: dominates(4, 1) = 1 (properly = 1)
// CHECK: dominates(4, 2) = 1 (properly = 1)
// CHECK: dominates(4, 3) = 1 (properly = 1)
// CHECK: dominates(4, 4) = 1 (properly = 1)

// CHECK: --- Block PostDominance relationship ---
// CHECK: postdominates(0, 0) = 1 (properly = 0)
// CHECK: postdominates(0, 1) = 0 (properly = 0)
// CHECK: postdominates(0, 2) = 0 (properly = 0)
// CHECK: postdominates(0, 3) = 0 (properly = 0)
// CHECK: postdominates(0, 4) = 0 (properly = 0)
// CHECK: postdominates(1, 0) = 1 (properly = 1)
// CHECK: postdominates(1, 1) = 1 (properly = 0)
// CHECK: postdominates(1, 2) = 0 (properly = 0)
// CHECK: postdominates(1, 3) = 0 (properly = 0)
// CHECK: postdominates(1, 4) = 0 (properly = 0)
// CHECK: postdominates(2, 0) = 1 (properly = 1)
// CHECK: postdominates(2, 1) = 1 (properly = 1)
// CHECK: postdominates(2, 2) = 1 (properly = 0)
// CHECK: postdominates(2, 3) = 0 (properly = 0)
// CHECK: postdominates(2, 4) = 0 (properly = 0)
// CHECK: postdominates(3, 0) = 1 (properly = 1)
// CHECK: postdominates(3, 1) = 1 (properly = 1)
// CHECK: postdominates(3, 2) = 1 (properly = 1)
// CHECK: postdominates(3, 3) = 1 (properly = 0)
// CHECK: postdominates(3, 4) = 0 (properly = 0)
// CHECK: postdominates(4, 0) = 1 (properly = 1)
// CHECK: postdominates(4, 1) = 1 (properly = 1)
// CHECK: postdominates(4, 2) = 1 (properly = 1)
// CHECK: postdominates(4, 3) = 1 (properly = 1)
// CHECK: postdominates(4, 4) = 1 (properly = 1)

// CHECK: module attributes {test.block_ids = array<i64: 4>} {
// CHECK:   func.func @nested_region2({{.*}}) attributes {test.block_ids = array<i64: 3>} {
// CHECK:     scf.for {{.*}} {
// CHECK:       scf.for {{.*}} {
// CHECK:         scf.for {{.*}} {
// CHECK:         } {test.block_ids = array<i64: 0>}
// CHECK:       } {test.block_ids = array<i64: 1>}
// CHECK:     } {test.block_ids = array<i64: 2>}
// CHECK:     return
// CHECK:   }
// CHECK: }

// -----

// CHECK-LABEL: Testing : func_loop_nested_region
func.func @func_loop_nested_region(
  %arg0 : i32,
  %arg1 : i32,
  %arg2 : index,
  %arg3 : index,
  %arg4 : index) {
  cf.br ^loopHeader(%arg0 : i32)
^loopHeader(%counter : i32):
  %lessThan = arith.cmpi slt, %counter, %arg1 : i32
  cf.cond_br %lessThan, ^loopBody, ^exit
^loopBody:
  %const0 = arith.constant 1 : i32
  %inc = arith.addi %counter, %const0 : i32
  scf.for %arg5 = %arg2 to %arg3 step %arg4 {
    scf.for %arg6 = %arg2 to %arg3 step %arg4 { }
  }
  cf.br ^loopHeader(%inc : i32)
^exit:
  return
}

// CHECK: --- DominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 0
// CHECK: Nearest(0, 2) = 0
// CHECK: Nearest(0, 3) = 0
// CHECK: Nearest(0, 4) = 0
// CHECK: Nearest(0, 5) = 0
// CHECK: Nearest(0, 6) = 6
// CHECK: Nearest(1, 0) = 0
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 1
// CHECK: Nearest(1, 3) = 1
// CHECK: Nearest(1, 4) = 1
// CHECK: Nearest(1, 5) = 1
// CHECK: Nearest(1, 6) = 6
// CHECK: Nearest(2, 0) = 0
// CHECK: Nearest(2, 1) = 1
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 2
// CHECK: Nearest(2, 4) = 2
// CHECK: Nearest(2, 5) = 1
// CHECK: Nearest(2, 6) = 6
// CHECK: Nearest(3, 0) = 0
// CHECK: Nearest(3, 1) = 1
// CHECK: Nearest(3, 2) = 2
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(3, 5) = 1
// CHECK: Nearest(3, 6) = 6
// CHECK: Nearest(4, 0) = 0
// CHECK: Nearest(4, 1) = 1
// CHECK: Nearest(4, 2) = 2
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4
// CHECK: Nearest(4, 5) = 1
// CHECK: Nearest(4, 6) = 6
// CHECK: Nearest(5, 0) = 0
// CHECK: Nearest(5, 1) = 1
// CHECK: Nearest(5, 2) = 1
// CHECK: Nearest(5, 3) = 1
// CHECK: Nearest(5, 4) = 1
// CHECK: Nearest(5, 5) = 5
// CHECK: Nearest(5, 6) = 6
// CHECK: Nearest(6, 0) = 6
// CHECK: Nearest(6, 1) = 6
// CHECK: Nearest(6, 2) = 6
// CHECK: Nearest(6, 3) = 6
// CHECK: Nearest(6, 4) = 6
// CHECK: Nearest(6, 5) = 6
// CHECK: Nearest(6, 6) = 6

// CHECK: --- PostDominanceInfo ---
// CHECK: Nearest(0, 0) = 0
// CHECK: Nearest(0, 1) = 1
// CHECK: Nearest(0, 2) = 1
// CHECK: Nearest(0, 3) = 1
// CHECK: Nearest(0, 4) = 1
// CHECK: Nearest(0, 5) = 5
// CHECK: Nearest(0, 6) = 6
// CHECK: Nearest(1, 0) = 1
// CHECK: Nearest(1, 1) = 1
// CHECK: Nearest(1, 2) = 1
// CHECK: Nearest(1, 3) = 1
// CHECK: Nearest(1, 4) = 1
// CHECK: Nearest(1, 5) = 5
// CHECK: Nearest(1, 6) = 6
// CHECK: Nearest(2, 0) = 1
// CHECK: Nearest(2, 1) = 1
// CHECK: Nearest(2, 2) = 2
// CHECK: Nearest(2, 3) = 2
// CHECK: Nearest(2, 4) = 2
// CHECK: Nearest(2, 5) = 5
// CHECK: Nearest(2, 6) = 6
// CHECK: Nearest(3, 0) = 1
// CHECK: Nearest(3, 1) = 1
// CHECK: Nearest(3, 2) = 2
// CHECK: Nearest(3, 3) = 3
// CHECK: Nearest(3, 4) = 4
// CHECK: Nearest(3, 5) = 5
// CHECK: Nearest(3, 6) = 6
// CHECK: Nearest(4, 0) = 1
// CHECK: Nearest(4, 1) = 1
// CHECK: Nearest(4, 2) = 2
// CHECK: Nearest(4, 3) = 4
// CHECK: Nearest(4, 4) = 4
// CHECK: Nearest(4, 5) = 5
// CHECK: Nearest(4, 6) = 6
// CHECK: Nearest(5, 0) = 5
// CHECK: Nearest(5, 1) = 5
// CHECK: Nearest(5, 2) = 5
// CHECK: Nearest(5, 3) = 5
// CHECK: Nearest(5, 4) = 5
// CHECK: Nearest(5, 5) = 5
// CHECK: Nearest(5, 6) = 6
// CHECK: Nearest(6, 0) = 6
// CHECK: Nearest(6, 1) = 6
// CHECK: Nearest(6, 2) = 6
// CHECK: Nearest(6, 3) = 6
// CHECK: Nearest(6, 4) = 6
// CHECK: Nearest(6, 5) = 6
// CHECK: Nearest(6, 6) = 6

// CHECK: --- Block Dominance relationship ---
// CHECK: dominates(0, 0) = 1 (properly = 0)
// CHECK: dominates(0, 1) = 1 (properly = 1)
// CHECK: dominates(0, 2) = 1 (properly = 1)
// CHECK: dominates(0, 3) = 1 (properly = 1)
// CHECK: dominates(0, 4) = 1 (properly = 1)
// CHECK: dominates(0, 5) = 1 (properly = 1)
// CHECK: dominates(0, 6) = 0 (properly = 0)
// CHECK: dominates(1, 0) = 0 (properly = 0)
// CHECK: dominates(1, 1) = 1 (properly = 0)
// CHECK: dominates(1, 2) = 1 (properly = 1)
// CHECK: dominates(1, 3) = 1 (properly = 1)
// CHECK: dominates(1, 4) = 1 (properly = 1)
// CHECK: dominates(1, 5) = 1 (properly = 1)
// CHECK: dominates(1, 6) = 0 (properly = 0)
// CHECK: dominates(2, 0) = 0 (properly = 0)
// CHECK: dominates(2, 1) = 0 (properly = 0)
// CHECK: dominates(2, 2) = 1 (properly = 0)
// CHECK: dominates(2, 3) = 1 (properly = 1)
// CHECK: dominates(2, 4) = 1 (properly = 1)
// CHECK: dominates(2, 5) = 0 (properly = 0)
// CHECK: dominates(2, 6) = 0 (properly = 0)
// CHECK: dominates(3, 0) = 0 (properly = 0)
// CHECK: dominates(3, 1) = 0 (properly = 0)
// CHECK: dominates(3, 2) = 0 (properly = 0)
// CHECK: dominates(3, 3) = 1 (properly = 0)
// CHECK: dominates(3, 4) = 0 (properly = 0)
// CHECK: dominates(3, 5) = 0 (properly = 0)
// CHECK: dominates(3, 6) = 0 (properly = 0)
// CHECK: dominates(4, 0) = 0 (properly = 0)
// CHECK: dominates(4, 1) = 0 (properly = 0)
// CHECK: dominates(4, 2) = 0 (properly = 0)
// CHECK: dominates(4, 3) = 1 (properly = 1)
// CHECK: dominates(4, 4) = 1 (properly = 0)
// CHECK: dominates(4, 5) = 0 (properly = 0)
// CHECK: dominates(4, 6) = 0 (properly = 0)
// CHECK: dominates(5, 0) = 0 (properly = 0)
// CHECK: dominates(5, 1) = 0 (properly = 0)
// CHECK: dominates(5, 2) = 0 (properly = 0)
// CHECK: dominates(5, 3) = 0 (properly = 0)
// CHECK: dominates(5, 4) = 0 (properly = 0)
// CHECK: dominates(5, 5) = 1 (properly = 0)
// CHECK: dominates(5, 6) = 0 (properly = 0)
// CHECK: dominates(6, 0) = 1 (properly = 1)
// CHECK: dominates(6, 1) = 1 (properly = 1)
// CHECK: dominates(6, 2) = 1 (properly = 1)
// CHECK: dominates(6, 3) = 1 (properly = 1)
// CHECK: dominates(6, 4) = 1 (properly = 1)
// CHECK: dominates(6, 5) = 1 (properly = 1)
// CHECK: dominates(6, 6) = 1 (properly = 1)

// CHECK: --- Block PostDominance relationship ---
// CHECK: postdominates(0, 0) = 1 (properly = 0)
// CHECK: postdominates(0, 1) = 0 (properly = 0)
// CHECK: postdominates(0, 2) = 0 (properly = 0)
// CHECK: postdominates(0, 3) = 0 (properly = 0)
// CHECK: postdominates(0, 4) = 0 (properly = 0)
// CHECK: postdominates(0, 5) = 0 (properly = 0)
// CHECK: postdominates(0, 6) = 0 (properly = 0)
// CHECK: postdominates(1, 0) = 1 (properly = 1)
// CHECK: postdominates(1, 1) = 1 (properly = 0)
// CHECK: postdominates(1, 2) = 1 (properly = 1)
// CHECK: postdominates(1, 3) = 1 (properly = 1)
// CHECK: postdominates(1, 4) = 1 (properly = 1)
// CHECK: postdominates(1, 5) = 0 (properly = 0)
// CHECK: postdominates(1, 6) = 0 (properly = 0)
// CHECK: postdominates(2, 0) = 0 (properly = 0)
// CHECK: postdominates(2, 1) = 0 (properly = 0)
// CHECK: postdominates(2, 2) = 1 (properly = 0)
// CHECK: postdominates(2, 3) = 1 (properly = 1)
// CHECK: postdominates(2, 4) = 1 (properly = 1)
// CHECK: postdominates(2, 5) = 0 (properly = 0)
// CHECK: postdominates(2, 6) = 0 (properly = 0)
// CHECK: postdominates(3, 0) = 0 (properly = 0)
// CHECK: postdominates(3, 1) = 0 (properly = 0)
// CHECK: postdominates(3, 2) = 0 (properly = 0)
// CHECK: postdominates(3, 3) = 1 (properly = 0)
// CHECK: postdominates(3, 4) = 0 (properly = 0)
// CHECK: postdominates(3, 5) = 0 (properly = 0)
// CHECK: postdominates(3, 6) = 0 (properly = 0)
// CHECK: postdominates(4, 0) = 0 (properly = 0)
// CHECK: postdominates(4, 1) = 0 (properly = 0)
// CHECK: postdominates(4, 2) = 0 (properly = 0)
// CHECK: postdominates(4, 3) = 1 (properly = 1)
// CHECK: postdominates(4, 4) = 1 (properly = 0)
// CHECK: postdominates(4, 5) = 0 (properly = 0)
// CHECK: postdominates(4, 6) = 0 (properly = 0)
// CHECK: postdominates(5, 0) = 1 (properly = 1)
// CHECK: postdominates(5, 1) = 1 (properly = 1)
// CHECK: postdominates(5, 2) = 1 (properly = 1)
// CHECK: postdominates(5, 3) = 1 (properly = 1)
// CHECK: postdominates(5, 4) = 1 (properly = 1)
// CHECK: postdominates(5, 5) = 1 (properly = 0)
// CHECK: postdominates(5, 6) = 0 (properly = 0)
// CHECK: postdominates(6, 0) = 1 (properly = 1)
// CHECK: postdominates(6, 1) = 1 (properly = 1)
// CHECK: postdominates(6, 2) = 1 (properly = 1)
// CHECK: postdominates(6, 3) = 1 (properly = 1)
// CHECK: postdominates(6, 4) = 1 (properly = 1)
// CHECK: postdominates(6, 5) = 1 (properly = 1)
// CHECK: postdominates(6, 6) = 1 (properly = 1)

// CHECK: module attributes {test.block_ids = array<i64: 6>} {
// CHECK:   func.func @func_loop_nested_region({{.*}}) attributes {test.block_ids = array<i64: 0, 1, 2, 5>} {
// CHECK:   ^{{.*}}
// CHECK:   ^{{.*}}
// CHECK:     scf.for {{.*}} {
// CHECK:       scf.for {{.*}} {
// CHECK:       } {test.block_ids = array<i64: 3>}
// CHECK:     } {test.block_ids = array<i64: 4>}
// CHECK:   ^{{.*}}
// CHECK:   }
// CHECK: }


// -----

// CHECK-LABEL: Testing : func_loop_early_exit
func.func @func_loop_early_exit(%cond : i1, %arg0 : index) -> index {
  %0 = scf.loop token(%outer) -> index {
    scf.loop token(%inner) {
      scf.if %cond {
        scf.break [%outer] %arg0 : index
      }
      "test.foo"() : () -> ()
      scf.break [%inner] {test.print_dominance = true}
    }
    scf.continue [%outer]
  }
  return %0 : index
}

// CHECK: postdominates(scf.break {{.*}} {test.print_dominance = true} {{.*}} scf.break
// CHECK-SAME: = 0
// CHECK: postdominates(scf.break {{.*}} {test.print_dominance = true} {{.*}} scf.if
// CHECK-SAME: = 0
// CHECK: postdominates(scf.break {{.*}} {test.print_dominance = true} {{.*}} "test.foo"
// CHECK-SAME: = 1
// CHECK: postdominates(scf.break {{.*}} {test.print_dominance = true} {{.*}} scf.break
// CHECK-SAME: = 1

// -----

// CHECK-LABEL: Testing : func_loop_early_exit_cross_block
func.func @func_loop_early_exit_cross_block(%cond : i1, %arg0 : index) -> index {
  %0 = scf.loop token(%outer) -> index {
    scf.loop token(%inner) {
      test.propagates_region_exits {
      ^bb0:
        cf.cond_br %cond, ^bb1, ^bb2
      ^bb1:
        scf.if %cond {
          scf.break [%outer] %arg0 : index
        }
        cf.br ^bb2
      ^bb2:
        "test.foo"() {test.print_dominance = true} : () -> ()
        "test.return"() : () -> ()
      }
      scf.break [%inner]
    }
    scf.continue [%outer]
  }
  return %0 : index
}

// CHECK: --- PostDominanceInfo ---
// CHECK: postdominates("test.foo"() {test.print_dominance = true} {{.*}} cf.cond_br
// CHECK-SAME: = 0
// CHECK: postdominates("test.foo"() {test.print_dominance = true} {{.*}} scf.if
// CHECK-SAME: = 0
// CHECK: postdominates("test.foo"() {test.print_dominance = true} {{.*}} cf.br
// CHECK-SAME: = 1
// CHECK: postdominates("test.foo"() {test.print_dominance = true} {{.*}} "test.foo"
// CHECK-SAME: = 1
// The escaping source block (^bb1, id 2) is not post-dominated by the CFG
// continuation (^bb2, id 3). The entry block (id 0) can escape as well.
// CHECK: --- Block PostDominance relationship ---
// CHECK: postdominates(3, 0) = 0 (properly = 0)
// CHECK: postdominates(3, 2) = 0 (properly = 0)

// -----

// The destination if is entered before its own escaping break. It therefore
// post-dominates the preceding operation, just as in the same-block case.
// CHECK-LABEL: Testing : func_cross_block_enter_escaping_op
func.func @func_cross_block_enter_escaping_op(%cond: i1) {
  scf.loop token(%token) {
    test.propagates_region_exits {
      "test.before"() : () -> ()
      cf.br ^next
    ^next:
      scf.if %cond {
        scf.break [%token]
      } {test.print_dominance}
      "test.return"() : () -> ()
    }
    scf.continue [%token]
  }
  return
}
// CHECK: --- PostDominanceInfo ---
// CHECK: postdominates(scf.if {{.*}}, "test.before"()
// CHECK-SAME: = 1
// CHECK: postdominates(scf.if {{.*}}, cf.br
// CHECK-SAME: = 1

// -----

// CHECK-LABEL: Testing : func_destination_block_early_exit
func.func @func_destination_block_early_exit(%cond: i1) {
  scf.loop token(%outer) {
    test.propagates_region_exits {
      cf.cond_br %cond, ^bb1, ^bb2
    ^bb1:
      cf.br ^bb2
    ^bb2:
      scf.if %cond { scf.break [%outer] }
      "test.foo"() {test.print_dominance = true} : () -> ()
      "test.return"() : () -> ()
    }
    scf.continue [%outer]
  }
  return
}
// CHECK: --- PostDominanceInfo ---
// CHECK: postdominates("test.foo"() {test.print_dominance = true} {{.*}} cf.cond_br
// CHECK-SAME: = 0
// CHECK: postdominates("test.foo"() {test.print_dominance = true} {{.*}} cf.br
// CHECK-SAME: = 0

// -----

// Nested exit edits invalidate the cached summaries and block-pair paths even
// if the containing region's block CFG is unchanged.
// CHECK-LABEL: Testing : func_exit_invalidation
// CHECK: Before removing exit: 0
// CHECK-NEXT: After removing exit: 1
// CHECK-NEXT: After inserting exit: 0
// CHECK-NEXT: After full invalidation: 0
func.func @func_exit_invalidation(%c: i1) attributes {test.exit_invalidation} {
  scf.loop token(%token) {
    test.propagates_region_exits {
      "test.from"() {test.from} : () -> ()
      cf.br ^middle
    ^middle:
      scf.if %c {
        scf.break [%token] {test.exit}
      }
      cf.br ^last
    ^last:
      "test.to"() {test.to} : () -> ()
      "test.return"() : () -> ()
    }
    scf.continue [%token]
  }
  return
}

// -----

// A CFG back-edge must terminate the escaping-path search and preserve the
// escaping edge from the cycle. An unreachable exit must not poison a query
// whose source cannot reach it.
// CHECK-LABEL: Testing : func_backedge_and_unreachable_exit
func.func @func_backedge_and_unreachable_exit(%c: i1) attributes {test.skip_common_dominator} {
  scf.loop token(%token) {
    test.propagates_region_exits {
      "test.before"() : () -> ()
      cf.br ^cycle
    ^cycle:
      scf.if %c { scf.break [%token] }
      cf.cond_br %c, ^cycle, ^last
    ^unreachable:
      scf.if %c { scf.break [%token] }
      cf.br ^last
    ^last:
      "test.after"() {test.print_dominance} : () -> ()
      "test.return"() : () -> ()
    }
    scf.continue [%token]
  }
  return
}
// CHECK: --- PostDominanceInfo ---
// CHECK: postdominates("test.after"() {{.*}} "test.before"()
// CHECK-SAME: = 0
// CHECK: postdominates("test.after"() {{.*}} cf.cond_br
// CHECK-SAME: = 0

// -----

// An unreachable exit is present in the summary but cannot bypass the
// destination from the entry block.
// CHECK-LABEL: Testing : func_unreachable_exit
func.func @func_unreachable_exit(%c: i1) attributes {test.skip_common_dominator} {
  scf.loop token(%token) {
    test.propagates_region_exits {
      "test.before"() : () -> ()
      cf.br ^last
    ^unreachable:
      scf.if %c { scf.break [%token] }
      cf.br ^last
    ^last:
      "test.after"() {test.print_dominance} : () -> ()
      "test.return"() : () -> ()
    }
    scf.continue [%token]
  }
  return
}
// CHECK: --- PostDominanceInfo ---
// CHECK: postdominates("test.after"() {{.*}} "test.before"()
// CHECK-SAME: = 1
// CHECK: postdominates("test.after"() {{.*}} cf.br
// CHECK-SAME: = 1
