// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(acc-partition-kernel-loops))' | FileCheck %s

// An unused reduction result has no user to move. The reduction stays on the
// sequential loop.

// CHECK-LABEL: func.func @dead_reduction
// CHECK:       scf.parallel
// CHECK:         %{{.*}} = scf.parallel
// CHECK:           scf.reduce
// CHECK:         } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK-NEXT:    scf.reduce
// CHECK-NEXT:  } {acc.par_dims = #acc<par_dims[block_x]>}
// CHECK-NOT:   acc.reduction_accumulate
func.func @dead_reduction() {
  %bx = acc.par_width par_dim(#acc.par_dim<block_x>)
  acc.compute_region launch(%arg0 = %bx) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = scf.parallel (%i) = (%c0) to (%c1) step (%c1) init (%c0) -> index {
      scf.reduce(%c0 : index) {
      ^bb0(%a: index, %b: index):
        scf.reduce.return %a : index
      }
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.kernels"}>
  return
}
