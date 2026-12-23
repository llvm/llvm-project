// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// CHECK-LABEL: @row_add__0
// CHECK: scf.reduce
// CHECK: {acc.par_dims = #acc<par_dims[thread_x]>}

acc.routine @acc_routine_0 func(@row_add__0) vector
func.func @row_add__0() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_0, <vector>, "row_add_">} {
  %0 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg4 = %0) {
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c0 = arith.constant 0 : index
    scf.parallel (%arg5) = (%c0) to (%c64) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
// -----

// Small trip count (ub < 16): block_x is not in available levels for a seq
// specialized routine, so block_x must not be assigned.
// CHECK-LABEL: @small_tc_routine_no_block_x
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}

acc.routine @acc_routine_small_tc func(@small_tc_routine_no_block_x) seq
func.func @small_tc_routine_no_block_x() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_small_tc, <seq>, "small_tc_">} {
  %c1_outer = arith.constant 1 : index
  %0 = acc.par_width %c1_outer par_dim(#acc.par_dim<sequential>)
  acc.compute_region launch(%arg0 = %0) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    scf.parallel (%arg1) = (%c0) to (%c8) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
// -----

// A loop level above the specialized routine is dropped. Levels at or below
// the routine are kept.
// CHECK-LABEL: @worker_drops_block
// CHECK: } {acc.par_dims = #acc<par_dims[thread_y, thread_x]>}

acc.routine @worker_drops_block_routine func(@worker_drops_block) worker
func.func @worker_drops_block() attributes {acc.specialized_routine = #acc.specialized_routine<@worker_drops_block_routine, <worker>, "worker_drops_block">} {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x, thread_y, thread_x]>}
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
// -----

// CHECK-LABEL: @vector_drops_block_and_thread_y
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}

acc.routine @vector_drops_routine func(@vector_drops_block_and_thread_y) vector
func.func @vector_drops_block_and_thread_y() attributes {acc.specialized_routine = #acc.specialized_routine<@vector_drops_routine, <vector>, "vector_drops">} {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x, thread_y, thread_x]>}
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
// -----

// CHECK-LABEL: @gang1_drops_block_y
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}

acc.routine @gang1_drops_routine func(@gang1_drops_block_y) gang(dim: 1 : i64)
func.func @gang1_drops_block_y() attributes {acc.specialized_routine = #acc.specialized_routine<@gang1_drops_routine, <gang_dim1>, "gang1_drops">} {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_y, block_x]>}
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
// -----

// CHECK-LABEL: @seq_drops_all
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}

acc.routine @seq_drops_routine func(@seq_drops_all) seq
func.func @seq_drops_all() attributes {acc.specialized_routine = #acc.specialized_routine<@seq_drops_routine, <seq>, "seq_drops">} {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x, thread_y, thread_x]>}
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
// -----

// Worker routine. The outer gang loop is above the routine and becomes
// sequential. The inner worker loop is at the routine level and is kept.
// CHECK-LABEL: @worker_nest_drops_gang
// CHECK: } {acc.par_dims = #acc<par_dims[thread_y]>}
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}

acc.routine @worker_nest_routine func(@worker_nest_drops_gang) worker
func.func @worker_nest_drops_gang() attributes {acc.specialized_routine = #acc.specialized_routine<@worker_nest_routine, <worker>, "worker_nest_drops_gang">} {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
      scf.parallel (%j) = (%c0) to (%c64) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_y]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.routine"}>
  return
}
