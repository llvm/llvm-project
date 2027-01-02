// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-cg-to-gpu))" -verify-diagnostics

// Making a value yielded from an acc.predicate_region available to the threads
// that skipped the region is not lowered yet.

func.func @predicate_region_results(%a: memref<i32>, %b: memref<32xi32>) {
  %c1_pw = arith.constant 1 : index
  %c32_pw = arith.constant 32 : index
  %bx = acc.par_width %c1_pw par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  // expected-error @below {{failed to legalize operation 'acc.compute_region'}}
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%ma = %a, %mb = %b) : (memref<i32>, memref<32xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    // expected-error @below {{not yet implemented: acc.predicate_region with results}}
    %r = acc.predicate_region -> (i32) {
      %v = memref.load %ma[] : memref<i32>
      acc.yield %v : i32
    }
    scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
      memref.store %r, %mb[%i] : memref<32xi32>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
