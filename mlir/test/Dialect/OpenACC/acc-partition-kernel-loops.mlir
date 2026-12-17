// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// One gang dimension becomes an outer block_x loop over the launch width and
// a sequential loop over the remaining iterations.

// CHECK-LABEL: func.func @gang_par_dims
// CHECK: acc.compute_region launch(%[[WIDTH:arg[0-9]+]] = %{{[^)]*}})
// CHECK: scf.parallel (%{{.*}}) = (%{{.*}}) to (%[[WIDTH]]) step (%{{.*}}) {
// CHECK:   scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:     memref.store
// CHECK:   } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gang_par_dims(%c0 : index, %c1 : index, %c8 : index, %c16 : index, %arr : memref<16xf32>, %val : f32) {
  %0 = acc.par_width par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%arg0 = %0) ins(%arg1 = %c0, %arg2 = %c1, %arg3 = %c8, %arg4 = %c16, %arg5 = %arr, %arg6 = %val) : (index, index, index, index, memref<16xf32>, f32) {
    scf.parallel (%iv) = (%arg1) to (%arg4) step (%arg2) {
      memref.store %arg6, %arg5[%iv] : memref<16xf32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// CHECK-LABEL: func.func @vector_par_dims
// CHECK: acc.compute_region launch(%[[WIDTH:arg[0-9]+]] = %{{[^)]*}})
// CHECK: scf.parallel (%{{.*}}) = (%{{.*}}) to (%[[WIDTH]]) step (%{{.*}}) {
// CHECK:   scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:     memref.store
// CHECK:   } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: } {acc.par_dims = #acc<par_dims[thread_x]>}
func.func @vector_par_dims(%c0 : index, %c1 : index, %c8 : index, %c16 : index, %arr : memref<16xf32>, %val : f32) {
  %0 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %0) ins(%arg1 = %c0, %arg2 = %c1, %arg3 = %c8, %arg4 = %c16, %arg5 = %arr, %arg6 = %val) : (index, index, index, index, memref<16xf32>, f32) {
    scf.parallel (%iv) = (%arg1) to (%arg4) step (%arg2) {
      memref.store %arg6, %arg5[%iv] : memref<16xf32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// Gang outside vector: block_x, then thread_x, then the sequential remainder.

// CHECK-LABEL: func.func @gv
// CHECK: scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:   scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:     scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:       memref.store
// CHECK:     } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:   } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gv(%c0 : index, %c1 : index, %c8 : index, %c16 : index, %arr : memref<16xf32>, %val : f32) {
  %0 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  %1 = acc.par_width par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%arg0 = %0, %arg1 = %1) ins(%arg2 = %c0, %arg3 = %c1, %arg4 = %c8, %arg5 = %c16, %arg6 = %arr, %arg7 = %val) : (index, index, index, index, memref<16xf32>, f32) {
    scf.parallel (%iv) = (%arg2) to (%arg5) step (%arg3) {
      memref.store %arg7, %arg6[%iv] : memref<16xf32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// An acc.kernels region partitions a loop nested in scf.for.

// CHECK-LABEL: func.func @gv_inner
// CHECK: scf.for
// CHECK:   scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:     scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:       scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:         memref.store
// CHECK:       } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:     } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK:   } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @gv_inner(%c0 : index, %c1 : index, %c8 : index, %c16 : index, %arr : memref<16xf32>, %val : f32) {
  %0 = acc.par_width par_dim(#acc.par_dim<block_x>)
  %1 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %0, %arg1 = %1) ins(%arg2 = %c0, %arg3 = %c1, %arg4 = %c8, %arg5 = %c16, %arg6 = %arr, %arg7 = %val) : (index, index, index, index, memref<16xf32>, f32) {
    scf.for %dummy = %arg2 to %arg5 step %arg3 {
      scf.parallel (%iv) = (%arg2) to (%arg5) step (%arg3) {
        memref.store %arg7, %arg6[%iv] : memref<16xf32>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    }
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}

// CHECK-LABEL: func.func @parallel_partitions_loop_in_for
// CHECK:       scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:         scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:           memref.store
// CHECK:         } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>}
// CHECK:       scf.for
// CHECK:         scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:           scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:             memref.store
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:         } {acc.par_dims = #acc<par_dims[thread_x]>}
func.func @parallel_partitions_loop_in_for(%c0 : index, %c1 : index, %c8 : index, %c16 : index, %arr : memref<16xf32>, %val : f32) {
  %bx = acc.par_width par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %bx, %arg1 = %tx) ins(%arg2 = %c0, %arg3 = %c1, %arg4 = %c8, %arg5 = %c16, %arg6 = %arr, %arg7 = %val) : (index, index, index, index, memref<16xf32>, f32) {
    scf.parallel (%i) = (%arg2) to (%arg5) step (%arg3) {
      memref.store %arg7, %arg6[%i] : memref<16xf32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    scf.for %dummy = %arg2 to %arg5 step %arg3 {
      scf.parallel (%j) = (%arg2) to (%arg4) step (%arg3) {
        memref.store %arg7, %arg6[%j] : memref<16xf32>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// Three already-separate loops each gain one strip: six loops, and no seventh.

// CHECK-LABEL: func.func @test5
// CHECK-COUNT-6: scf.parallel
// CHECK-NOT: scf.parallel
func.func @test5() {
  %c128 = arith.constant 128 : index
  %c200 = arith.constant 200 : index
  %c100 = arith.constant 100 : index
  %0 = acc.par_width %c100 par_dim(#acc.par_dim<block_x>)
  %1 = acc.par_width %c200 par_dim(#acc.par_dim<block_y>)
  %2 = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg0 = %0, %arg1 = %1, %arg2 = %2) {
      %c300 = arith.constant 300 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.parallel (%arg3) = (%c0) to (%c300) step (%c1) {
        scf.parallel (%arg4) = (%c0) to (%c300) step (%c1) {
          scf.parallel (%arg5) = (%c0) to (%c300) step (%c1) {
            scf.reduce
          } {acc.par_dims = #acc<par_dims[thread_x]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_y]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// num_workers(1) keeps thread_y width 1, and the nested thread_x width stays 32.

// CHECK-LABEL: func.func @worker_par_width_one_not_clamped
// CHECK-DAG: [[C1:%.*]] = arith.constant 1 : index
// CHECK-DAG: [[PWY:%.*]] = acc.par_width [[C1]] par_dim(#acc.par_dim<thread_y>)
// CHECK-DAG: [[C32:%.*]] = arith.constant 32 : index
// CHECK-DAG: acc.par_width [[C32]] par_dim(#acc.par_dim<thread_x>)
func.func @worker_par_width_one_not_clamped() {
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %pw_w = acc.par_width %c1 par_dim(#acc.par_dim<thread_y>)
  %pw_x = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %pw_w, %arg1 = %pw_x) {
    %c0 = arith.constant 0 : index
    %c1_inner = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %cst = arith.constant 0.0 : f32
    scf.parallel (%i) = (%c0) to (%c16) step (%c1_inner) {
      %c0_in = arith.constant 0 : index
      %c1_in = arith.constant 1 : index
      %c2_in = arith.constant 2 : index
      %cst_in = arith.constant 0.0 : f32
      %local = memref.alloca() : memref<f32>
      %sum = scf.parallel (%j) = (%c0_in) to (%c2_in) step (%c1_in) init (%cst_in) -> f32 {
        scf.reduce(%cst_in : f32) {
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          scf.reduce.return %s : f32
        }
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      acc.reduction_accumulate %sum to %local <add> par_dims(#acc<par_dims[thread_x]>) : f32 -> memref<f32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_y]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// A thread loop with a thread reduction in its body clamps a wider constant
// par_width to that loop's constant trip count. The strip is bounded by the
// clamped width.

// CHECK-LABEL: func.func @thread_width_clamped_to_trip_count
// CHECK-DAG: %[[TRIP:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[PW:.*]] = acc.par_width %[[TRIP]] par_dim(#acc.par_dim<thread_x>)
// CHECK:     acc.compute_region launch(%[[WIDTH:arg[0-9]+]] = %[[PW]])
// CHECK:     scf.parallel (%{{.*}}) = (%{{.*}}) to (%[[WIDTH]]) step (%{{.*}}) {
// CHECK:       acc.reduction_accumulate
// CHECK:     } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:     } {acc.par_dims = #acc<par_dims[thread_x]>}
func.func @thread_width_clamped_to_trip_count() {
  %c32 = arith.constant 32 : index
  %pw = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %pw) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 1.0 : f32
    %local = memref.alloca() : memref<f32>
    scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
      acc.reduction_accumulate %cst to %local <add> par_dims(#acc<par_dims[thread_x]>) : f32 -> memref<f32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
