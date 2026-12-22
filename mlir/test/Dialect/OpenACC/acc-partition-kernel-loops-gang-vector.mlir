// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// The reduction accumulate follows the sequential loop, inside the thread and
// block strips.

// CHECK-LABEL: func.func @loop_gang_vector
// CHECK:       scf.parallel
// CHECK:         scf.parallel
// CHECK:           %[[RED:.*]] = scf.parallel
// CHECK:           } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:      acc.reduction_accumulate %[[RED]] to %[[DEST:.*]] <add> par_dims(#acc<par_dims[block_x, thread_x]>) : f32 -> memref<f32>
// CHECK-NEXT:      scf.reduce
// CHECK-NEXT:    } {acc.par_dims = #acc<par_dims[thread_x]>}
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @loop_gang_vector(%a: memref<1000xi32>, %r: memref<f32>) {
  %c8 = arith.constant 8 : index
  %c128 = arith.constant 128 : index
  %bx = acc.par_width %c8 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%arg0 = %bx, %arg1 = %tx) ins(%arg2 = %r, %arg3 = %a) : (memref<f32>, memref<1000xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1000 = arith.constant 1000 : index
    %cst = arith.constant 0.000000e+00 : f32
    %red = scf.parallel (%i) = (%c0) to (%c1000) step (%c1) init (%cst) -> f32 {
      %v = memref.load %arg3[%i] : memref<1000xi32>
      %f = arith.sitofp %v : i32 to f32
      scf.reduce(%f : f32) {
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        scf.reduce.return %sum : f32
      }
    } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    acc.reduction_accumulate %red to %arg2 <add> par_dims(#acc<par_dims[block_x, thread_x]>) : f32 -> memref<f32>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// A reduction that is not a loop result is the load and accumulate after the
// loop. Both move into the strip, immediately after the sequential loop.

// CHECK-LABEL: func.func @explicit_reduction
// CHECK:       scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:         scf.parallel (%{{.*}}) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CHECK:           scf.reduce
// CHECK:         } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:    memref.load
// CHECK-NEXT:    acc.reduction_accumulate %{{.*}} to %{{.*}} <add> par_dims(#acc<par_dims[block_x]>) : f32 -> memref<f32>
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @explicit_reduction(%src: memref<f32>, %dst: memref<f32>) {
  %c8 = arith.constant 8 : index
  %bx = acc.par_width %c8 par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%arg0 = %bx) ins(%arg1 = %src, %arg2 = %dst) : (memref<f32>, memref<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    scf.parallel (%i) = (%c0) to (%c16) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    %v = memref.load %arg1[] : memref<f32>
    acc.reduction_accumulate %v to %arg2 <add> par_dims(#acc<par_dims[block_x]>) : f32 -> memref<f32>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
