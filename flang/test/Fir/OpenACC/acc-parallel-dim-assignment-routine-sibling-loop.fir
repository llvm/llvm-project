// RUN: fir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// A vector routine called from a sequential loop next to a parallel loop only
// limits the loops enclosing the call. The sibling parallel loop still takes
// the vector level.
// CHECK-LABEL: @vector_call_in_sibling_loop
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: fir.call @vector_callee()
// CHECK: acc.par_dims = #acc<par_dims[block_x]>}
acc.routine @vector_routine func(@vector_callee) vector
func.func @vector_call_in_sibling_loop(%n: index) {
  acc.kernel_environment {
    %c32 = arith.constant 32 : index
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg0 = %tx) ins(%arg1 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.parallel (%j) = (%c0) to (%arg1) step (%c1) {
          scf.reduce
        }
        scf.for %k = %c0 to %arg1 step %c1 {
          fir.call @vector_callee() : () -> ()
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
func.func private @vector_callee()
    attributes {acc.routine_info = #acc.routine_info<[@vector_routine]>}

// -----

// Same nest with no level given on any loop.
// CHECK-LABEL: @vector_call_in_sibling_loop_flexible
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: fir.call @vector_callee_flexible()
// CHECK: acc.par_dims = #acc<par_dims[block_x]>}
acc.routine @vector_routine_flexible func(@vector_callee_flexible) vector
func.func @vector_call_in_sibling_loop_flexible(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%arg0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.parallel (%j) = (%c0) to (%arg0) step (%c1) {
          scf.reduce
        }
        scf.for %k = %c0 to %arg0 step %c1 {
          fir.call @vector_callee_flexible() : () -> ()
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
func.func private @vector_callee_flexible()
    attributes {acc.routine_info = #acc.routine_info<[@vector_routine_flexible]>}

// -----

// A gang routine called next to the inner loop keeps the outer loop off the
// block level, on every branch. The inner loops do not enclose the call and
// take the block level instead.
// CHECK-LABEL: @gang_call_in_sibling_loop
// CHECK: acc.compute_region
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: fir.call @gang_callee()
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
acc.routine @gang_routine func(@gang_callee) gang
func.func @gang_call_in_sibling_loop(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%arg0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.parallel (%j) = (%c0) to (%arg0) step (%c1) {
          scf.reduce
        }
        scf.parallel (%m) = (%c0) to (%arg0) step (%c1) {
          scf.reduce
        }
        scf.for %k = %c0 to %arg0 step %c1 {
          fir.call @gang_callee() : () -> ()
        } {acc.par_dims = #acc<par_dims[sequential]>}
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
func.func private @gang_callee()
    attributes {acc.routine_info = #acc.routine_info<[@gang_routine]>}

// -----

// A loop enclosing the call stays above the routine's level. The innermost
// loop calls a vector routine and no other thread level is offered, so it
// stays sequential.
// CHECK-LABEL: @vector_call_in_inner_loop
// CHECK: acc.compute_region
// CHECK: fir.call @vector_callee_inner()
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: acc.par_dims = #acc<par_dims[block_x]>}
acc.routine @vector_routine_inner func(@vector_callee_inner) vector
func.func @vector_call_in_inner_loop(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%arg0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.parallel (%j) = (%c0) to (%arg0) step (%c1) {
          fir.call @vector_callee_inner() : () -> ()
          scf.reduce
        }
        scf.reduce
      }
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
func.func private @vector_callee_inner()
    attributes {acc.routine_info = #acc.routine_info<[@vector_routine_inner]>}
