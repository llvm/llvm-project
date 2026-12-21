// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" --split-input-file | FileCheck %s

// Collapsed loops of varying depth, scalar reductions mixed with collapse,
// partial gang clauses, and multi-variable reduction clauses.

// A collapsed loop inside an acc.kernels region has no par_dims going in:
// acc.kernels relies entirely on this pass for per-loop level inference, the
// same default assignment an acc.parallel loop would get.
// CHECK-LABEL: @kernels_implicit_collapse3
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: } {acc.collapse_count = 3 : i64, acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @kernels_implicit_collapse3(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%a0) step (%c1) {
        scf.reduce
      } {acc.collapse_count = 3 : i64}
      acc.yield
    } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}>
  }
  return
}

// -----

// Plain collapse(3)/(4), no reduction: both depths get the same default
// block_x/thread_x split and the grid is sized to exactly cover the trip
// count, since there is no reduction to force a grid-wide combine point.
// CHECK-LABEL: @collapse3_no_reduction
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: } {acc.collapse_count = 3 : i64, acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @collapse3_no_reduction(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%a0) step (%c1) {
        scf.reduce
      } {acc.collapse_count = 3 : i64}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// CHECK-LABEL: @collapse4_no_reduction
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: } {acc.collapse_count = 4 : i64, acc.grid_covers_trip_count, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @collapse4_no_reduction(%n: index) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n) : (index) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%i) = (%c0) to (%a0) step (%c1) {
        scf.reduce
      } {acc.collapse_count = 4 : i64}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A flat collapse(4) loop (all four dims merged into one scf.parallel, no
// nesting) with a reduction: the reduction clamps the block_x grid cap to
// the smaller bound, but thread_x stays at the flat 128 default. The
// nested-pure-thread_x-loop shrink only fires for a reduction loop nested
// under a separate block_x loop, which this flat shape is not.
// CHECK-LABEL: @collapse4_reduction_flat
// CHECK: %[[CAP:.*]] = arith.constant 65535 : index
// CHECK: %[[GRID:.*]] = arith.minui %{{.*}}, %[[CAP]]
// CHECK: acc.par_width %[[GRID]] par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: } {acc.collapse_count = 4 : i64, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @collapse4_reduction_flat(%n: index, %acc0: memref<f32>) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n, %a1 = %acc0) : (index, memref<f32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cst = arith.constant 0.0 : f32
      %red = scf.parallel (%i) = (%c0) to (%a0) step (%c1) init (%cst) -> f32 {
        %v = memref.load %a1[] : memref<f32>
        scf.reduce(%v : f32) {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }
      } {acc.collapse_count = 4 : i64}
      memref.store %red, %a1[] : memref<f32>
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// A bare gang clause pre-assigns block_x on a collapse(3) reduction loop.
// Nothing else in the nest uses thread_x, so the loop keeps block_x and also
// takes thread_x. The reduction still clamps the block_x grid.
// CHECK-LABEL: @collapse3_bare_gang_reduction
// CHECK: %[[CAP:.*]] = arith.constant 65535 : index
// CHECK: %[[GRID:.*]] = arith.minui %{{.*}}, %[[CAP]]
// CHECK: acc.par_width %[[GRID]] par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: } {acc.collapse_count = 3 : i64, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @collapse3_bare_gang_reduction(%n: index, %acc0: memref<f32>) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n, %a1 = %acc0) : (index, memref<f32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cst = arith.constant 0.0 : f32
      %red = scf.parallel (%i) = (%c0) to (%a0) step (%c1) init (%cst) -> f32 {
        %v = memref.load %a1[] : memref<f32>
        scf.reduce(%v : f32) {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }
      } {acc.collapse_count = 3 : i64, acc.par_dims = #acc<par_dims[block_x]>}
      memref.store %red, %a1[] : memref<f32>
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// Two separate reduction(...) clauses on one loop lower to two scf.parallel
// results; the block-reduction check must still find at least one of them.
// CHECK-LABEL: @two_separate_reduction_clauses
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: scf.parallel{{.*}}init (%{{.*}}, %{{.*}})
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @two_separate_reduction_clauses(%n: index, %acc0: memref<f32>, %acc1: memref<f32>) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n, %a1 = %acc0, %a2 = %acc1) : (index, memref<f32>, memref<f32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cst = arith.constant 0.0 : f32
      %r0, %r1 = scf.parallel (%i) = (%c0) to (%a0) step (%c1) init (%cst, %cst) -> (f32, f32) {
        %v0 = memref.load %a1[] : memref<f32>
        %v1 = memref.load %a2[] : memref<f32>
        scf.reduce(%v0, %v1 : f32, f32) {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }, {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }
      }
      memref.store %r0, %a1[] : memref<f32>
      memref.store %r1, %a2[] : memref<f32>
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// -----

// Six reduction variables in a single clause under collapse(2): the block
// reduction check only needs to find one qualifying reduction, regardless of
// how many results the loop carries.
// CHECK-LABEL: @six_var_reduction_clause
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<block_x>)
// CHECK: acc.par_width %{{.*}} par_dim(#acc.par_dim<thread_x>)
// CHECK: scf.parallel{{.*}}-> (f32, f32, f32, f32, f32, f32)
// CHECK: } {acc.collapse_count = 2 : i64, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
func.func @six_var_reduction_clause(%n: index, %acc0: memref<f32>) {
  acc.kernel_environment {
    acc.compute_region ins(%a0 = %n, %a1 = %acc0) : (index, memref<f32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cst = arith.constant 0.0 : f32
      %r:6 = scf.parallel (%i) = (%c0) to (%a0) step (%c1)
          init (%cst, %cst, %cst, %cst, %cst, %cst) -> (f32, f32, f32, f32, f32, f32) {
        %v = memref.load %a1[] : memref<f32>
        scf.reduce(%v, %v, %v, %v, %v, %v : f32, f32, f32, f32, f32, f32) {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }, {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }, {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }, {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }, {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }, {
        ^bb0(%lhs: f32, %rhs: f32):
          %s = arith.addf %lhs, %rhs : f32
          scf.reduce.return %s : f32
        }
      } {acc.collapse_count = 2 : i64}
      memref.store %r#0, %a1[] : memref<f32>
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}
