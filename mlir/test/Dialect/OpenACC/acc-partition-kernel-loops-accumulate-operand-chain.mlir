// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// The value of a trailing reduction accumulate is read through a memref.cast
// that sits after the loop. The cast and the load must move with the
// accumulate. Otherwise the moved load would use the cast's result, which is
// defined after the loop.

// The loop becomes a sequential loop inside a thread_x strip loop. The whole
// chain lands in the strip loop body after the sequential loop, in order.
//
// CHECK-LABEL: func.func @accumulate_through_cast
// CHECK:         scf.parallel
// CHECK:           scf.parallel
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:      %[[M:.*]] = memref.cast %{{.*}} : memref<1xi32> to memref<?xi32>
// CHECK-NEXT:      %[[VAL:.*]] = memref.load %[[M]][%{{.*}}]
// CHECK-NEXT:      acc.reduction_accumulate %[[VAL]] to %[[M]] <add>
// CHECK-NEXT:      scf.reduce
// CHECK-NEXT:    } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK-NEXT:    acc.yield
func.func @accumulate_through_cast(%arg0: memref<1xi32>) {
  %c32 = arith.constant 32 : index
  %pw_x = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg1 = %pw_x) ins(%arg2 = %arg0)
      : (memref<1xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c1_i32 = arith.constant 1 : i32
    scf.parallel (%i) = (%c0) to (%c16) step (%c1) {
      %v = memref.load %arg2[%c0] : memref<1xi32>
      %s = arith.addi %v, %c1_i32 : i32
      memref.store %s, %arg2[%c0] : memref<1xi32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    %m = memref.cast %arg2 : memref<1xi32> to memref<?xi32>
    %x = memref.load %m[%c0] : memref<?xi32>
    acc.reduction_accumulate %x to %m <add> par_dims(#acc<par_dims[thread_x]>)
        : i32 -> memref<?xi32>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
