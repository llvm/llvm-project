// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// A vector loop with trip count == thread_x width is fully covered, so the
// remainder loop steps by its upper bound. The reduction stays on that loop.

// CHECK-LABEL: func.func @vector_fully_covered
// CHECK:       acc.compute_region launch(%[[WIDTH:[a-zA-Z0-9_]+]] = %{{.*}}) ins(%[[TRIP:[a-zA-Z0-9_]+]] = %{{.*}}, %[[R:[a-zA-Z0-9_]+]] = %{{.*}}, %[[A:[a-zA-Z0-9_]+]] = %{{.*}})
// CHECK:         %[[CST:[a-zA-Z0-9_]+]] = arith.constant 0.000000e+00 : f64
// The outer loop is mapped to thread_x over the full dim width.
// CHECK:         scf.parallel (%[[TX:[a-zA-Z0-9_]+]]) = (%{{.*}}) to (%[[WIDTH]]) step (%{{.*}}) {
// CHECK:           %[[OFF:[a-zA-Z0-9_]+]] = arith.addi
// The covered inner loop steps by its own upper bound, carrying the reduction.
// CHECK:           %[[RED:[a-zA-Z0-9_]+]] = scf.parallel (%[[IV:[a-zA-Z0-9_]+]]) = (%[[OFF]]) to (%[[TRIP]]) step (%[[TRIP]]) init (%[[CST]]) -> f64 {
// CHECK:             %[[LD:[a-zA-Z0-9_]+]] = memref.load %[[A]][%[[IV]]]
// CHECK:             scf.reduce(%[[LD]] : f64) {
// CHECK:             ^bb0(%[[LHS:[a-zA-Z0-9_]+]]: f64, %[[RHS:[a-zA-Z0-9_]+]]: f64):
// CHECK:               %[[ADD:[a-zA-Z0-9_]+]] = arith.addf %[[LHS]], %[[RHS]] : f64
// CHECK:               scf.reduce.return %[[ADD]] : f64
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK:           acc.reduction_accumulate %[[RED]] to %[[R]] <add> par_dims(#acc<par_dims[thread_x]>) : f64 -> memref<f64>
// CHECK:         } {acc.par_dims = #acc<par_dims[thread_x]>}
func.func @vector_fully_covered(%n: index, %a: memref<?xf64>, %r: memref<f64>) {
  %width = acc.par_width %n par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %width) ins(%arg1 = %n, %arg2 = %r, %arg3 = %a) : (index, memref<f64>, memref<?xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.000000e+00 : f64
    %red = scf.parallel (%j) = (%c0) to (%arg1) step (%c1) init (%cst) -> f64 {
      %v = memref.load %arg3[%j] : memref<?xf64>
      scf.reduce(%v : f64) {
      ^bb0(%lhs: f64, %rhs: f64):
        %sum = arith.addf %lhs, %rhs : f64
        scf.reduce.return %sum : f64
      }
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.reduction_accumulate %red to %arg2 <add> par_dims(#acc<par_dims[thread_x]>) : f64 -> memref<f64>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
