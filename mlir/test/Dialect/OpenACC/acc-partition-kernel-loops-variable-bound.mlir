// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// The outer loop is sequential and keeps its variable bounds. The vector loop
// inside scf.for is partitioned across the thread_x width.

// CHECK-LABEL: func.func @nested_loop_variable_bound
// CHECK: acc.compute_region launch(%[[WIDTH:arg[0-9]+]] = %{{[^)]*}})
// CHECK: scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:   scf.for
// CHECK:     scf.parallel (%{{.*}}) = (%{{.*}}) to (%[[WIDTH]]) step (%{{.*}}) {
// CHECK:       scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:         memref.store
// CHECK:       } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:     } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
func.func @nested_loop_variable_bound(%lb : index, %c1 : index, %c2 : index, %arr : memref<2x2x2xi32>) {
  %0 = acc.par_width par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %0) ins(%arg1 = %lb, %arg2 = %c1, %arg3 = %c2, %arg4 = %arr) : (index, index, index, memref<2x2x2xi32>) {
    scf.parallel (%i) = (%arg1) to (%arg3) step (%arg2) {
      scf.for %j = %arg2 to %arg3 step %arg2 {
        scf.parallel (%k) = (%arg2) to (%arg3) step (%arg2) {
          %val = arith.constant 1 : i32
          memref.store %val, %arg4[%i, %j, %k] : memref<2x2x2xi32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[thread_x]>}
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[sequential]>}
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}
