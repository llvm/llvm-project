// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// An unmapped reduction under a sequential loop runs in every block, so the
// planner does not assign it a block level: a per-block partial has no
// grid-wide combine point before it is read back. A block level the loop
// already carries (e.g. from an explicit `gang` clause) is kept; see
// @explicit_gang_reduction_under_seq_loop.
// CHECK-LABEL: @reduction_under_seq_loop
// CHECK: scf.parallel
// CHECK-NOT: acc.par_dims = #acc<par_dims[block_x
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>

func.func @reduction_under_seq_loop(%arg0: memref<64x64xf64>, %arg1: memref<f64>) {
  %pw_block_x = acc.par_width par_dim(#acc.par_dim<block_x>)
  %pw_thread_x = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%a0 = %pw_block_x, %a1 = %pw_thread_x) ins(%a2 = %arg0, %a3 = %arg1) : (memref<64x64xf64>, memref<f64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f64
    %sum = scf.for %k = %c0 to %c10 step %c1 iter_args(%acc = %cst) -> (f64) {
      %max = scf.parallel (%j) = (%c0) to (%c64) step (%c1) init (%cst) -> f64 {
        %v = memref.load %a2[%j, %j] : memref<64x64xf64>
        scf.reduce(%v : f64) {
        ^bb0(%lhs: f64, %rhs: f64):
          %m = arith.maxnumf %lhs, %rhs : f64
          scf.reduce.return %m : f64
        }
      }
      %next = arith.addf %acc, %max : f64
      scf.yield %next : f64
    }
    memref.store %sum, %a3[] : memref<f64>
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  return
}
// A do-while loop runs the reduction on every block just like a counted one.
// CHECK-LABEL: @reduction_under_while_loop
// CHECK: scf.parallel
// CHECK-NOT: acc.par_dims = #acc<par_dims[block_x
// CHECK: acc.par_dims = #acc<par_dims[thread_x]>

func.func @reduction_under_while_loop(%arg0: memref<64xf64>, %arg1: memref<f64>) {
  %pw_block_x = acc.par_width par_dim(#acc.par_dim<block_x>)
  %pw_thread_x = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%a0 = %pw_block_x, %a1 = %pw_thread_x) ins(%a2 = %arg0, %a3 = %arg1) : (memref<64xf64>, memref<f64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f64
    %k = scf.while (%iv = %c0) : (index) -> index {
      %cond = arith.cmpi slt, %iv, %c3 : index
      scf.condition(%cond) %iv : index
    } do {
    ^bb0(%iv: index):
      %sum = scf.parallel (%i) = (%c0) to (%c64) step (%c1) init (%cst) -> f64 {
        %v = memref.load %a2[%i] : memref<64xf64>
        scf.reduce(%v : f64) {
        ^bb0(%lhs: f64, %rhs: f64):
          %s = arith.addf %lhs, %rhs : f64
          scf.reduce.return %s : f64
        }
      }
      memref.store %sum, %a3[] : memref<f64>
      %next = arith.addi %iv, %c1 : index
      scf.yield %next : index
    }
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  return
}

// -----

// A result stored to memory outside the kernel is lowered to a cross-block
// atomic, so the blocks may share the work.
// CHECK-LABEL: @stored_reduction_result
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>

func.func @stored_reduction_result(%arg0: memref<64xf32>, %arg1: memref<f32>) {
  %pw_block_x = acc.par_width par_dim(#acc.par_dim<block_x>)
  %pw_thread_x = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%a0 = %pw_block_x, %a1 = %pw_thread_x) ins(%a2 = %arg0, %a3 = %arg1) : (memref<64xf32>, memref<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f32
    %sum = scf.parallel (%i) = (%c0) to (%c64) step (%c1) init (%cst) -> f32 {
      %v = memref.load %a2[%i] : memref<64xf32>
      scf.reduce(%v : f32) {
      ^bb0(%lhs: f32, %rhs: f32):
        %s = arith.addf %lhs, %rhs : f32
        scf.reduce.return %s : f32
      }
    }
    memref.store %sum, %a3[] : memref<f32>
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  return
}

// -----

// Two outermost loops in one region, both under the same enclosing loop, which
// already splits their iterations across blocks. Neither reduction is run whole
// by every block, so both may use a block dimension. The predicate reads only
// the enclosing loops, so planning order must not change its answer: the second
// loop is assigned exactly what the first one is.
// CHECK-LABEL: @sibling_reductions_under_block_for
// CHECK-COUNT-2: acc.par_dims = #acc<par_dims[block_x, thread_x]>
// CHECK-NOT: } {acc.par_dims = #acc<par_dims[block_x]>}

func.func @sibling_reductions_under_block_for(%arg0: memref<64xf64>, %arg1: memref<f64>, %arg2: memref<f64>) {
  %pw_block_x = acc.par_width par_dim(#acc.par_dim<block_x>)
  %pw_thread_x = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%a0 = %pw_block_x, %a1 = %pw_thread_x) ins(%a2 = %arg0, %a3 = %arg1, %a4 = %arg2) : (memref<64xf64>, memref<f64>, memref<f64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f64
    scf.for %k = %c0 to %c10 step %c1 {
      %sum = scf.parallel (%i) = (%c0) to (%c64) step (%c1) init (%cst) -> f64 {
        %v = memref.load %a2[%i] : memref<64xf64>
        scf.reduce(%v : f64) {
        ^bb0(%lhs: f64, %rhs: f64):
          %s = arith.addf %lhs, %rhs : f64
          scf.reduce.return %s : f64
        }
      }
      memref.store %sum, %a3[] : memref<f64>
      %max = scf.parallel (%j) = (%c0) to (%c64) step (%c1) init (%cst) -> f64 {
        %v = memref.load %a2[%j] : memref<64xf64>
        scf.reduce(%v : f64) {
        ^bb0(%lhs: f64, %rhs: f64):
          %m = arith.maxnumf %lhs, %rhs : f64
          scf.reduce.return %m : f64
        }
      }
      memref.store %max, %a4[] : memref<f64>
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  return
}

// -----

// A result folded into the variable's old value becomes an atomic combine, so
// the blocks may share the work.
// CHECK-LABEL: @combined_reduction_result
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>

func.func @combined_reduction_result(%arg0: memref<64xf32>, %arg1: memref<f32>) {
  %pw_block_x = acc.par_width par_dim(#acc.par_dim<block_x>)
  %pw_thread_x = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%a0 = %pw_block_x, %a1 = %pw_thread_x) ins(%a2 = %arg0, %a3 = %arg1) : (memref<64xf32>, memref<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f32
    %sum = scf.parallel (%i) = (%c0) to (%c64) step (%c1) init (%cst) -> f32 {
      %v = memref.load %a2[%i] : memref<64xf32>
      scf.reduce(%v : f32) {
      ^bb0(%lhs: f32, %rhs: f32):
        %s = arith.addf %lhs, %rhs : f32
        scf.reduce.return %s : f32
      }
    }
    %old = memref.load %a3[] : memref<f32>
    %new = arith.addf %old, %sum : f32
    memref.store %new, %a3[] : memref<f32>
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  return
}

// -----

// A reduction under a sequential loop that already carries a block level (e.g.
// from an explicit `gang` clause) keeps it.
// CHECK-LABEL: @explicit_gang_reduction_under_seq_loop
// CHECK: acc.par_dims = #acc<par_dims[block_x, thread_x]>

func.func @explicit_gang_reduction_under_seq_loop(%arg0: memref<64xf64>, %arg1: memref<f64>) {
  %pw_block_x = acc.par_width par_dim(#acc.par_dim<block_x>)
  %pw_thread_x = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%a0 = %pw_block_x, %a1 = %pw_thread_x) ins(%a2 = %arg0, %a3 = %arg1) : (memref<64xf64>, memref<f64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f64
    %sum = scf.for %k = %c0 to %c10 step %c1 iter_args(%acc = %cst) -> (f64) {
      %red = scf.parallel (%j) = (%c0) to (%c64) step (%c1) init (%cst) -> f64 {
        %v = memref.load %a2[%j] : memref<64xf64>
        scf.reduce(%v : f64) {
        ^bb0(%lhs: f64, %rhs: f64):
          %s = arith.addf %lhs, %rhs : f64
          scf.reduce.return %s : f64
        }
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      %next = arith.addf %acc, %red : f64
      scf.yield %next : f64
    }
    memref.store %sum, %a3[] : memref<f64>
    acc.yield
  } <{origin = "acc.parallel", par_mapping = #acc.par_mapping<prescriptive>}>
  return
}
